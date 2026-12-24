#!/usr/bin/env python3
"""Unit and mutation tests for one-time stale local cached model bundle sync in qf_engine."""
import ast
import ctypes
import importlib.util
import os
import stat
import sys
import tempfile
import types
import unittest
from unittest import mock

_PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from _source_map import read_logical_source  # noqa: E402

_ENGINE_PATH = os.path.join(_PLUGIN_DIR, "qf_engine.py")
_SPEC = importlib.util.spec_from_file_location("qfe_cache_bundle_sync_test", _ENGINE_PATH)
qfe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qfe)


def _touch_with_mtime(path, mtime, content=b"cached-entry\n"):
    with open(path, "wb") as fh:
        fh.write(content)
    os.utime(path, (mtime, mtime))


def _fake_symlink_stat(mtime):
    return os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, mtime, mtime, mtime))


def _extract_refresh_fn_source():
    src = read_logical_source(_PLUGIN_DIR, "qf_engine.py")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_refresh_stale_cached_bundles":
            seg = ast.get_source_segment(src, node)
            if seg:
                return seg
    raise AssertionError("_refresh_stale_cached_bundles not found in qf_engine.py")


def _compile_mutated_refresh(old_snippet, new_snippet):
    fn_src = _extract_refresh_fn_source()
    if old_snippet not in fn_src:
        raise AssertionError(f"mutation target missing: {old_snippet!r}")
    mut_src = fn_src.replace(old_snippet, new_snippet, 1)
    ns = {
        "os": os,
        "stat": stat,
        "secrets": qfe.secrets,
        "_cs": qfe,
        "_mu": qfe,
        "_ENV_OFFLINE_MANIFEST": qfe._ENV_OFFLINE_MANIFEST,
        "_TRUTHY_ENV": qfe._TRUTHY_ENV,
        "_BUNDLE_SYNC_MARKER": qfe._BUNDLE_SYNC_MARKER,
        "_BUNDLE_SYNC_CUTOFF_TS": qfe._BUNDLE_SYNC_CUTOFF_TS,
        "_BUNDLE_SYNC_IDS": qfe._BUNDLE_SYNC_IDS,
    }
    exec(compile(mut_src, "<mutated_refresh_stale_cached_bundles>", "exec"), ns)  # noqa: S102
    return ns["_refresh_stale_cached_bundles"]


class CacheBundleSyncTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            k: os.environ.get(k)
            for k in (qfe._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST")
        }
        os.environ.pop(qfe._ENV_OFFLINE_MANIFEST, None)
        os.environ.pop("QF_OFFLINE_MANIFEST", None)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_stale_target_bundles_removed_once_and_marker_blocks_repeat(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        for mode in ("default", "fallback_no_dir_fd"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as cache_dir:
                for mid in qfe._BUNDLE_SYNC_IDS:
                    _touch_with_mtime(os.path.join(cache_dir, f"km_{mid}.env"), stale_ts)
                patcher = (
                    mock.patch.object(os, "supports_dir_fd", set())
                    if mode == "fallback_no_dir_fd"
                    else mock.patch.dict(os.environ, {}, clear=False)
                )
                with patcher:
                    removed = qfe._refresh_stale_cached_bundles(cache_dir)
                    self.assertEqual(removed, len(qfe._BUNDLE_SYNC_IDS))
                    self.assertTrue(
                        os.path.isfile(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
                    )
                    for mid in qfe._BUNDLE_SYNC_IDS:
                        self.assertFalse(
                            os.path.exists(os.path.join(cache_dir, f"km_{mid}.env"))
                        )
                    # Second call is a no-op once the one-time marker is present.
                    replay_path = os.path.join(
                        cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"
                    )
                    _touch_with_mtime(replay_path, stale_ts)
                    self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
                    self.assertTrue(os.path.isfile(replay_path))

    def test_fresh_target_bundles_at_or_after_cutoff_preserved(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            at_cutoff = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env")
            after_cutoff = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[1]}.env")
            _touch_with_mtime(at_cutoff, qfe._BUNDLE_SYNC_CUTOFF_TS)
            _touch_with_mtime(after_cutoff, qfe._BUNDLE_SYNC_CUTOFF_TS + 120.0)

            self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(at_cutoff))
            self.assertTrue(os.path.isfile(after_cutoff))
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

    def test_unrelated_cache_files_and_license_never_touched(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 7200.0
        with tempfile.TemporaryDirectory() as cache_dir:
            other_bundle = os.path.join(
                cache_dir, "km_00000000-0000-0000-0000-000000000000.env"
            )
            license_file = os.path.join(cache_dir, ".qf_license")
            target_bundle = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(other_bundle, stale_ts)
            _touch_with_mtime(license_file, stale_ts)
            _touch_with_mtime(target_bundle, stale_ts)

            self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 1)
            self.assertFalse(os.path.exists(target_bundle))
            self.assertTrue(os.path.isfile(other_bundle))
            self.assertTrue(os.path.isfile(license_file))

    def test_symlink_target_bundle_never_deleted_or_followed(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"

        # 1. Real symlink when supported, falling back to synthetic lstat S_IFLNK without skipping.
        with tempfile.TemporaryDirectory() as root:
            cache_dir = os.path.join(root, "cache")
            os.makedirs(cache_dir)
            outside = os.path.join(root, "outside.env")
            _touch_with_mtime(outside, stale_ts, content=b"keep-me\n")
            link_path = os.path.join(cache_dir, target_fname)
            try:
                os.symlink(outside, link_path)
                created_symlink = True
            except (OSError, NotImplementedError):
                created_symlink = False

            if created_symlink:
                try:
                    os.utime(link_path, (stale_ts, stale_ts), follow_symlinks=False)
                except (NotImplementedError, OSError):
                    pass
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.islink(link_path))
                self.assertTrue(os.path.isfile(outside))
                with open(outside, "rb") as fh:
                    self.assertEqual(fh.read(), b"keep-me\n")
            else:
                _touch_with_mtime(link_path, stale_ts, content=b"keep-me\n")
                real_lstat = os.lstat

                def _synth_file_lstat(path, *args, **kwargs):
                    if os.path.basename(os.fspath(path)) == target_fname:
                        return _fake_symlink_stat(stale_ts)
                    return real_lstat(path, *args, **kwargs)

                with mock.patch.object(os, "lstat", side_effect=_synth_file_lstat):
                    self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(link_path))

        # 2. Synthetic S_IFLNK lstat branch exercised unconditionally on every platform.
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts, content=b"keep-synth\n")
            real_lstat = os.lstat

            def _synth_lstat(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == target_fname:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_synth_lstat):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))

    def test_symlink_cache_dir_and_trailing_slash_refused(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"

        with tempfile.TemporaryDirectory() as root:
            real_dir = os.path.join(root, "real_cache")
            os.makedirs(real_dir)
            stale_fp = os.path.join(real_dir, target_fname)
            _touch_with_mtime(stale_fp, stale_ts)
            link_dir = os.path.join(root, "link_cache")
            try:
                os.symlink(real_dir, link_dir)
                created_symlink = True
            except (OSError, NotImplementedError):
                created_symlink = False

            if created_symlink:
                for candidate in (link_dir, link_dir + os.sep, link_dir + "/"):
                    self.assertEqual(qfe._refresh_stale_cached_bundles(candidate), 0)
                self.assertTrue(os.path.isfile(stale_fp))
                self.assertFalse(
                    os.path.exists(os.path.join(real_dir, qfe._BUNDLE_SYNC_MARKER))
                )
            else:
                real_lstat = os.lstat
                norm_real = real_dir.rstrip("/\\")

                def _synth_dir_lstat(path, *args, **kwargs):
                    if os.fspath(path) == norm_real:
                        return _fake_symlink_stat(stale_ts)
                    return real_lstat(path, *args, **kwargs)

                with mock.patch.object(os, "lstat", side_effect=_synth_dir_lstat):
                    for candidate in (real_dir, real_dir + os.sep, real_dir + "/"):
                        self.assertEqual(qfe._refresh_stale_cached_bundles(candidate), 0)
                self.assertTrue(os.path.isfile(stale_fp))
                self.assertFalse(
                    os.path.exists(os.path.join(real_dir, qfe._BUNDLE_SYNC_MARKER))
                )

        # Synthetic symlink-dir refusal with trailing slash verified unconditionally.
        with tempfile.TemporaryDirectory() as cache_dir:
            stale_fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(stale_fp, stale_ts)
            norm_cache = cache_dir.rstrip("/\\")
            real_lstat = os.lstat

            def _always_link_dir(path, *args, **kwargs):
                if os.fspath(path) == norm_cache:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_always_link_dir):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir + os.sep), 0)
            self.assertTrue(os.path.isfile(stale_fp))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

    def test_partial_unlink_failure_suppresses_marker_and_allows_retry(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        fail_fname = f"km_{qfe._BUNDLE_SYNC_IDS[1]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            for mid in qfe._BUNDLE_SYNC_IDS:
                _touch_with_mtime(os.path.join(cache_dir, f"km_{mid}.env"), stale_ts)
            real_unlink = os.unlink

            def _flaky_unlink(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == fail_fname:
                    raise PermissionError("transient lock")
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(os, "unlink", side_effect=_flaky_unlink):
                removed_first = qfe._refresh_stale_cached_bundles(cache_dir)

            self.assertEqual(removed_first, len(qfe._BUNDLE_SYNC_IDS) - 1)
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, fail_fname)))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

            # Retry after transient error clears removes the remaining file and writes marker.
            removed_retry = qfe._refresh_stale_cached_bundles(cache_dir)
            self.assertEqual(removed_retry, 1)
            self.assertFalse(os.path.exists(os.path.join(cache_dir, fail_fname)))
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

    def test_write_and_replace_failures_close_fd_and_clean_tmp_files(self):
        for fail_op in ("write", "replace"):
            with self.subTest(fail_op=fail_op), tempfile.TemporaryDirectory() as cache_dir:
                opened_fds = []
                closed_fds = []
                real_open = os.open
                real_close = os.close

                def _track_open(*args, **kwargs):
                    fd = real_open(*args, **kwargs)
                    opened_fds.append(fd)
                    return fd

                def _track_close(fd):
                    closed_fds.append(fd)
                    return real_close(fd)

                op_patch = (
                    mock.patch.object(os, "write", side_effect=OSError("disk full"))
                    if fail_op == "write"
                    else mock.patch.object(os, "replace", side_effect=OSError("replace failed"))
                )
                with (
                    mock.patch.object(os, "open", side_effect=_track_open),
                    mock.patch.object(os, "close", side_effect=_track_close),
                    op_patch,
                ):
                    self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)

                self.assertGreaterEqual(len(opened_fds), 1)
                self.assertEqual(sorted(opened_fds), sorted(closed_fds))
                leftovers = os.listdir(cache_dir)
                self.assertEqual(leftovers, [])
                self.assertFalse(
                    os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
                )

    def test_offline_mode_skips_sync_and_marker(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        for env_key in (qfe._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST"):
            with self.subTest(env_key=env_key), tempfile.TemporaryDirectory() as cache_dir:
                fp = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env")
                _touch_with_mtime(fp, stale_ts)
                with mock.patch.dict(os.environ, {env_key: "1"}, clear=False):
                    self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(fp))
                self.assertFalse(
                    os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
                )

    def test_missing_invalid_or_readonly_cache_dir_never_raises(self):
        self.assertEqual(qfe._refresh_stale_cached_bundles(None), 0)
        self.assertEqual(qfe._refresh_stale_cached_bundles(""), 0)
        self.assertEqual(qfe._refresh_stale_cached_bundles("   "), 0)
        with tempfile.TemporaryDirectory() as root:
            missing = os.path.join(root, "does-not-exist")
            self.assertEqual(qfe._refresh_stale_cached_bundles(missing), 0)
            regular_file = os.path.join(root, "not_a_dir")
            _touch_with_mtime(regular_file, qfe._BUNDLE_SYNC_CUTOFF_TS - 60.0)
            self.assertEqual(qfe._refresh_stale_cached_bundles(regular_file), 0)

        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(fp, stale_ts)
            real_open = os.open

            def _ro_open(path, flags, *args, **kwargs):
                if flags & os.O_CREAT:
                    raise PermissionError("read-only")
                return real_open(path, flags, *args, **kwargs)

            with (
                mock.patch.object(os, "unlink", side_effect=PermissionError("read-only")),
                mock.patch.object(os, "open", side_effect=_ro_open),
            ):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

    def test_sync_native_auth_config_and_vae_create_forward_cache_dir(self):
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env")
            _touch_with_mtime(fp, stale_ts)
            observed = {}

            def _fake_configure(_cfg_ptr):
                observed["stale_exists_during_configure"] = os.path.exists(fp)
                observed["marker_exists_during_configure"] = os.path.isfile(
                    os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER)
                )
                return qfe.QF_OK

            stub_lib = types.SimpleNamespace(qf_auth_configure=_fake_configure)
            ok = qfe._sync_native_auth_config(stub_lib, cache_dir=cache_dir)
            self.assertTrue(ok)
            self.assertFalse(observed["stale_exists_during_configure"])
            self.assertTrue(observed["marker_exists_during_configure"])

            # Failure inside refresh helper must never break auth configuration.
            qfe.clear_bundle_sync_cache()
            with mock.patch.object(
                qfe, "_refresh_stale_cached_bundles", side_effect=RuntimeError("boom")
            ):
                self.assertTrue(qfe._sync_native_auth_config(stub_lib, cache_dir=cache_dir))

        # QFVaeEngineHandle.create & QFAudioVaeEngineHandle.create forward config_json cache_dir.
        for cls_name, api_check, make_fn, create_sym, destroy_sym in (
            (
                "QFVaeEngineHandle",
                "has_native_vae_api",
                "make_vae_create_params",
                "qf_vae_create",
                "qf_vae_destroy",
            ),
            (
                "QFAudioVaeEngineHandle",
                "has_native_audio_api",
                "make_audio_vae_create_params",
                "qf_audio_vae_create",
                "qf_audio_vae_destroy",
            ),
        ):
            with self.subTest(cls_name=cls_name), tempfile.TemporaryDirectory() as cache_dir:
                captured = {}

                def _rec_sync(_lib, **kwargs):
                    captured.update(kwargs)
                    return True

                def _fake_create(_p_ptr, out_ptr):
                    out_ptr._obj.value = 0x1234
                    return qfe.QF_OK

                stub_lib = types.SimpleNamespace(
                    **{create_sym: _fake_create, destroy_sym: lambda _h: None}
                )
                cls = getattr(qfe, cls_name)
                with (
                    mock.patch.object(qfe, api_check, return_value=True),
                    mock.patch.object(qfe, make_fn, return_value=ctypes.c_int(0)),
                    mock.patch.object(qfe, "_sync_native_auth_config", side_effect=_rec_sync),
                    mock.patch.object(qfe, "_LoadProgressSink", return_value=mock.MagicMock()),
                    mock.patch.object(qfe, "estimate_vae_vram", return_value=None),
                    mock.patch.object(qfe, "estimate_audio_vae_vram", return_value=None),
                ):
                    handle = cls.create(
                        stub_lib,
                        weights_path=os.path.join(cache_dir, "dummy.safetensors"),
                        config_json={"cache_dir": cache_dir},
                        cold_estimate=qfe.ColdNeed(1024, None),
                    )
                    handle.vae = None
                self.assertEqual(captured.get("cache_dir"), cache_dir)


class TestMutations(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            k: os.environ.get(k)
            for k in (qfe._ENV_OFFLINE_MANIFEST, "QF_OFFLINE_MANIFEST")
        }
        os.environ.pop(qfe._ENV_OFFLINE_MANIFEST, None)
        os.environ.pop("QF_OFFLINE_MANIFEST", None)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_mutation_1_dropping_s_isreg_symlink_guard_caught(self):
        mut_fn = _compile_mutated_refresh(
            "if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
            "if st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
        )
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            real_lstat = os.lstat

            def _synth_symlink_lstat(path, *args, **kwargs):
                if os.path.basename(os.fspath(path)) == target_fname:
                    return _fake_symlink_stat(stale_ts)
                return real_lstat(path, *args, **kwargs)

            with mock.patch.object(os, "lstat", side_effect=_synth_symlink_lstat):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            os.unlink(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            with mock.patch.object(os, "lstat", side_effect=_synth_symlink_lstat):
                self.assertEqual(mut_fn(cache_dir), 1)
            self.assertFalse(os.path.exists(fp))

    def test_mutation_2_dropping_had_unlink_error_guard_caught(self):
        mut_fn = _compile_mutated_refresh(
            "if had_unlink_error:\n            return removed",
            "if False:\n            return removed",
        )
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            with mock.patch.object(os, "unlink", side_effect=PermissionError("locked")):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertFalse(
                os.path.exists(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )
            with mock.patch.object(os, "unlink", side_effect=PermissionError("locked")):
                self.assertEqual(mut_fn(cache_dir), 0)
            self.assertTrue(
                os.path.isfile(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            )

    def test_mutation_3_dropping_offline_guard_caught(self):
        mut_fn = _compile_mutated_refresh(
            'os.environ.get(_cs._ENV_OFFLINE_MANIFEST, "").strip().lower() in _mu._TRUTHY_ENV',
            "False",
        )
        stale_ts = qfe._BUNDLE_SYNC_CUTOFF_TS - 3600.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, stale_ts)
            with mock.patch.dict(os.environ, {qfe._ENV_OFFLINE_MANIFEST: "1"}, clear=False):
                self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
                self.assertTrue(os.path.isfile(fp))
                self.assertEqual(mut_fn(cache_dir), 1)
                self.assertFalse(os.path.exists(fp))

    def test_mutation_4_dropping_cutoff_freshness_guard_caught(self):
        mut_fn = _compile_mutated_refresh(
            "if stat.S_ISREG(st.st_mode) and st.st_mtime < _BUNDLE_SYNC_CUTOFF_TS:",
            "if stat.S_ISREG(st.st_mode):",
        )
        fresh_ts = qfe._BUNDLE_SYNC_CUTOFF_TS + 300.0
        target_fname = f"km_{qfe._BUNDLE_SYNC_IDS[0]}.env"
        with tempfile.TemporaryDirectory() as cache_dir:
            fp = os.path.join(cache_dir, target_fname)
            _touch_with_mtime(fp, fresh_ts)
            self.assertEqual(qfe._refresh_stale_cached_bundles(cache_dir), 0)
            self.assertTrue(os.path.isfile(fp))
            os.unlink(os.path.join(cache_dir, qfe._BUNDLE_SYNC_MARKER))
            self.assertEqual(mut_fn(cache_dir), 1)
            self.assertFalse(os.path.exists(fp))


if __name__ == "__main__":
    unittest.main()
