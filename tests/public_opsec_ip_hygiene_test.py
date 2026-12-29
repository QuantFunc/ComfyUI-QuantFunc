#!/usr/bin/env python3
"""Permanent three-tier, five-channel zero-self-leak hygiene gate for ComfyUI-QuantFunc.

Enforces public repository hygiene across:
  - Tier 1: all tracked text files (including this file with zero self-exemption)
            for personal/container/Windows paths, private native source extensions,
            draft placeholders, private org URLs, and hashed internal identifiers.
  - Tier 2: all public surfaces (READMEs, docs/*.md, SECURITY.md, LICENSE,
            .gitignore, configs/*/qf_native.json, all 20 example workflows with
            dual-field MarkdownNote parity, and ComfyUI node UI copy) using
            dual-view HTML/Markdown normalization, narrow multi-suffix
            .safetensors masking, five-channel hash/structural scanning,
            legal/contact checks, and canonical documentation link checks.
  - Tier 3: all tracked Python files' docstrings, comments, raised error messages
            (including f-string static segments), and CLI help strings, while
            preserving Class B runtime compatibility symbols with zero false positives.

All negative-control and mutation fixtures are constructed dynamically at runtime so
this test file never carries plaintext banned tokens.

Run:
  CUDA_VISIBLE_DEVICES="" python3 tests/public_opsec_ip_hygiene_test.py -v
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import tokenize
import unittest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
_SELF_REL = "tests/public_opsec_ip_hygiene_test.py"
_BIN_EXTS = frozenset({
    ".png", ".webp", ".jpg", ".jpeg", ".gif", ".ico",
    ".so", ".dll", ".dylib", ".bin", ".safetensors",
})
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha(s: str) -> str:
    return hashlib.sha256(s.lower().encode("utf-8")).hexdigest()


def _u(hex_str: str) -> str:
    return bytes.fromhex(hex_str).decode("utf-8")


# ---------------------------------------------------------------------------
# SHA-256 digest tables (lowercase UTF-8) — zero plaintext sensitive terms
# ---------------------------------------------------------------------------

T1_IDENTS = frozenset({
    "098b546754277425a59560b4db41c0201fafc6ffe5c1e2e1631c33d260e03b1d",
    "0ef0969ec9a3407b355d1c109b5a87bf1b38162cd5c5e0063136b512f6314bd4",
    "0ff696151b289b31463cbfb341c5a7256833f5cb11ba8f1aa0f72718fa16272f",
    "12119fae6d588d58d4aabbc8bb331e91ff81c06f52387dd1f13966c1d985e80c",
    "1e80298de15df38640e46d3d00ccb787b30b3da2964f7352f660dad82a177a4f",
    "218abb7d994046322b68c2e9b990d0212530f06cb64b1e8104a1813113458c0f",
    "259f15b6632dc19300e92a4cbe258c8addaa9b17d1dc981e0f3649d7927b2045",
    "30cf8a3372a12e9ff33e1e585eb52e7eb7730069c2c246a0695f44318ba61c92",
    "3df3a8ff18237f04f2262ebf3ea8c8dd14340591720e1ca4847617408da8e4f4",
    "3f5e03687e420d02c5f01d0ba48a71eda1783f6dcecb88a9f40734973814c456",
    "478f9ac0b54eaa5ece73640e7d0295fd6f4e4e61a0bc7fd2696ea08b984e063d",
    "54e8ad25797e3897b688a7be93bb3fb9f393326fbf02766e0b8d884befa2f826",
    "5b69e0f88022c61698777e7bf15bbccf0fe346b04d1a6589a7c4c62c76e8de2e",
    "609a4acc4deadf28cf4d1febadaf6f80c5677cd4556e799a74109b0fd3268b4f",
    "628612b803c647a7de70f0306c6bbc489d8b75e6ffef150b70a1553a5a7abbeb",
    "6d42265e972027170263fed83fdc1cdb94d4d21e82de98f85ab9a424c3e55ea3",
    "86428b22de5ebf41bea7fc9c9165e1fa008001e9e9792511d2c65935ccbebb8d",
    "8e06fd02c01b37feb254b42adeee1c05caacc0eeb8de44116c410cba6c0ad1ef",
    "99e1ea0dc21155f199005f8c0bebdfaab72da093e94882e313aa2e92048cb36e",
    "ac03c4104fc26943e79f2e86aecc1b94a3aa59a0e9f97003d4cf65fcd69ff966",
    "b09712244e784538c7cc23ff43c0fbf4e3257bfd86ee7fe99c5117b6707f1e04",
    "b30290ba751bc306219cdcbeec5a1eba8bcb3708c16790b152da877ee12e729d",
    "b345b7ee005cb7b51404832b40541792dedbb37a01a892a2086a2205f07ba430",
    "b733a316346377f4a3211f758ec4d5f89f9b617d6cb4b39ab0a6cf93f45ffed2",
    "c4ea68822dbc6b64e41f464cc0ddcb4d2ac7327e542f1b7fc53c150f3af2c14f",
    "d9121033e6f6e27a8907f99080076da779ad7fc3916d17280ed234ad2fc3332b",
    "de53fff8f4331bab20f3ae9d185b0dfd528bfbc7ef6607fe1b0d7a4e895109b3",
})

T1_NGRAMS = frozenset({
    "06394f870e867275a9396ebbbaa54ee0494a12d3d29acdd46e231441c0dd12e8",
    "217768b4c8f5b763a489663dca2c15a4d86a3917a03f7d7c132c3863045dd276",
    "285f10e63679846990fa9d325f4002d9314a216a140c6d6c94a0d8f0b8e7b851",
    "389badd4f40a9b3cd05b6e457740975a63f4b74a3d5cd3d67d6be067abd3b846",
    "4363428c5f5590a68309131b813561e3dc43a4338f917a661ab21abcd84dc731",
    "4bfec17cab44ce2d09a1ef09adb29079206a4d144365f49583c14a942b4ec668",
    "8b4d2cdf997a6b3b27dc36cb0c7079035b06c385f7af81ee025edd73541cec98",
    "8ea9ad2fcf0dfc187b4008ad966daf244b8a43c86d44f43447dbc9b1837d79e2",
    "ce4a233aeeff701dec8aaff97497ddee1d5d21b247d382076ff7b1687de343cb",
    "e36ab61e5475c96ab363319f3c148179636f6d42065945e22fadd0feeff1e2a2",
    "ea13730b0b9b3b714a1f7535e5e015e4ea5f8be3b37c31d52d05879242a142b1",
    "fb307ac4188459a124311a6cac24b1f5e765e66078d252f619b46a702588927a",
})

T1_CJK = frozenset({
    "7ba00927dde9122f96860ec7221e00a828ad0c5bdcbf991373d7e0a9aa4a9279",
})

T2_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    4: frozenset({
        "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
    }),
    5: frozenset({
        "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
        "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
    }),
    6: frozenset({
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
    }),
    7: frozenset({
        "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
        "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
        "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
        "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
        "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
    }),
    8: frozenset({
        "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
        "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
        "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
    }),
    9: frozenset({
        "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
        "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
        "8fafe9554e6bb27ec13e66c41832be3eda1e16459d6e154a6f2ae9b0cf2b5fa3",
    }),
    10: frozenset({
        "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
        "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
        "7e9ef9f7d01ca5bc8797c8054eb91543c911d65195145385285d853b7911875a",
    }),
    11: frozenset({
        "a41c8f7ae14265077a7ea45c4d7ff6ea62ace47d2fe31c23ae220ea30370b1cd",
    }),
    12: frozenset({
        "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
        "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
        "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
        "9c2a61677ac1165387882bf0c963532783ba646b399ce10c3d8d1ed48db7af18",
        "d8d7278da44a5d110ddba9452492de2ee4578596d46910d8eb32705649f08598",
    }),
    15: frozenset({
        "b494d2bbdd19ddc7ad1d0e23a29ef09510217e09565bcffddbbb78d8fab2f363",
    }),
    17: frozenset({
        "6eeed045dcb241007ca397dafae9c3eb21ed7e13f757c971f8d21442f4dfe5ad",
    }),
}
T3_SUBSTR_BY_LEN: dict[int, frozenset[str]] = {
    4: frozenset({
        "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
    }),
    5: frozenset({
        "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
        "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
    }),
    6: frozenset({
        "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
    }),
    7: frozenset({
        "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
        "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
        "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
        "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
        "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
    }),
    8: frozenset({
        "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
        "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
    }),
    9: frozenset({
        "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
    }),
    10: frozenset({
        "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
        "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
    }),
    12: frozenset({
        "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
        "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
        "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
    }),
}
SUBSTR_HASHES = frozenset().union(*T2_SUBSTR_BY_LEN.values())
SUBSTR_LENS = tuple(sorted(T2_SUBSTR_BY_LEN))

T2_ONLY_IDENTS = frozenset({
    "029a00824aff3f56fc751946a670b262aa95885e33af6cca15973fa087e12949",
    "06269721b3d395fb79d0338485d7e4509843c7657d7df1d31b639814a2bdc6aa",
    "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
    "0cfaadabd8ae52ca4157deaaf2661f858f970f50a7a5986c79d89e0c180a664d",
    "0dd35a397dbd0cf7c6d56cf7fca60063f0352064005c09d2e41b75db49ca402f",
    "0e168de84dff3f372b8e98663db07acd528340313cde44260194f4ce664d0790",
    "0e8501e7304489e95548844cc398f456c489ad6d93dc32e65bd5ff8be8f2e829",
    "101dfd46b498c067a3da88e2ba49ea04818838ed7ae2a8fdb3d12ce4f765ed33",
    "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
    "1af58b189f8e6c0b36b6f974805707f25e48aabd5faee403007408f64e28dc9d",
    "1cfbd7ad23ba6eedcc6907f9faa6ac41039c05d5695a02d5c2ffc03a8d7d80a0",
    "1d944677ba1ee5bd215725759798786d68142f9342a0fef6955473bd4a04527c",
    "20cb29728d922417a764787cf91832cfa8bbcfc0152a6220244869e89c766b4c",
    "275c44eb35f6d6239879471e0718085f0311384bf98d450dc1383d0bec57e80c",
    "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
    "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
    "2f4fd1be015dcbcf24aba2fb99057c06101215896ef11448c9a55d5c64963c07",
    "31de72fa580dee1861d6e719d636bb9781c516bbec853455b9b8ce6b4ade4416",
    "31fc85d2393a405cd73611240f448097c99df522f7557c315435b61a4b2fb0c9",
    "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
    "368935e3a8a345089c38547e51e0af2d49b625c8c287bff2f515c408c492c66e",
    "3914f758cf7f1f4b05a004cdb4786c9603ed65c3bbdbbb056980f6f0b34e28d3",
    "3d95cd82d448c58fff35c3a3cbf124ce4e385adb3de5222cf3e776fd29e21bf9",
    "3e7572d78adbc32b21c34d8d78bb2e86e1880c9b4dc4d498aeee95b022ae8e09",
    "456477e4cbab7113c4bfef8693f6b6579f06ee5df0f7ca76456b0f73dd4a2d56",
    "467f4e75096067722f9e559c4f0a96a150cfa21572f3411d9eda66f3decf5255",
    "47dd447011e938525bc3f4cc14c79651c429b30013f5369c23655217769f31e6",
    "499a97ccced1afbc3a262a969058d354a6347353c36c951f4fc4631596dbb3e4",
    "4c3b07f1986f0bb6e070b3e9f583fac807ea884d3fc8a2a5e3b3e9d538e0e05c",
    "4e41bafdce36e630a1fa4033a9ea8bb33cdcf33d761639368f8ad423571bacdd",
    "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
    "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
    "515f3f510efacd0b0a709746b30f5674b298a6fbed90b150d930a11755031b58",
    "59f350bb802b1abe28c325f1845d145c7b1185335c32d9dd433f172bf46dc321",
    "5a1c29bac810eae8fe54d144099ca8a817832d7d4920ab43067a660fc65c131d",
    "616a167bfc14894714ba17fbc3457e06d0c8e7bd484f523de51d683467f75e90",
    "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
    "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
    "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
    "69b7c7c5771013e93babfbe522b6b696c6d1fc9422cc324f4c2461ec14b5e22d",
    "6a406152d00694615f91b8b047dc939d75c834790e521ff3997e3734111518e6",
    "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
    "6cbbb54d4652c7050f36cdd909badcc948efa0473a7931d51d1068e420e835f2",
    "6d5b77ef420890cbffc1012c3434f16ae63bc69bfb075f792c71791b71c685d4",
    "6dadb3c2db037b7efe8c248e05ef039d0d78899544d7e82dfd6d8aa0aec3bc37",
    "6eeed045dcb241007ca397dafae9c3eb21ed7e13f757c971f8d21442f4dfe5ad",
    "750b43de8575782cdab310794ff471f270a01c4115fd62f9e68fedf805bf7263",
    "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
    "7a4a8eda84a4afcd252809e325a5ab8baaba3de92a632061c7239f997926db1a",
    "7e9ef9f7d01ca5bc8797c8054eb91543c911d65195145385285d853b7911875a",
    "7fb779beea1f6d50aa6f8f9a9ed12d2ef27caa3f6a5f35fb71979b5b634f0667",
    "8094895940c5a1ff53f26b63ca60dbea4711642163c4589aa5933335495696e6",
    "8247182523b25424c2f612fbdc9ba5d7b0127da371b559c38915ded95af9960a",
    "8437f70e17dc7d5bba82cc4d80da22a49872cbad7617e10bc7125841f873f698",
    "874e5e9eed5c955c658e18e78f9fbb817ebfa60aeaf6e6aa562eb529d81d163c",
    "8c632dbf0400e74f40010874f75075986037afa20533fa8e80846bcffaddbd70",
    "8fafe9554e6bb27ec13e66c41832be3eda1e16459d6e154a6f2ae9b0cf2b5fa3",
    "90e998a9b4e0886edf537345449bb3a03da93b8758b09a7c39b846e5fd0ef50b",
    "914f4a3b926b7c06bc1afdff0935eed2a40abcf346d23e3960f84a536f7c978f",
    "91717453347c77114287fc2752f57c7c0cf970fcef5c30637a35e5cac9504c60",
    "938bfdc3ca5e24059b20e3da655a34e0a9907f365499ca3c68a95a65cc6a848a",
    "98748d57796a9cb1485c11845b18dff280f98624492f1810ed09aac9411a9f41",
    "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
    "9c2a61677ac1165387882bf0c963532783ba646b399ce10c3d8d1ed48db7af18",
    "9fa6b973c6e8e9bfe9ad3e022c8e1d69d4b5d604bea5373840a7dfc74fb6b30d",
    "a38d3c0eed2458f86c2829505812c69a63cb9b2479ee6ab4d9c60624c2053502",
    "a41c8f7ae14265077a7ea45c4d7ff6ea62ace47d2fe31c23ae220ea30370b1cd",
    "a45c12e1ed008ac0ff7eb191ea5de06309b7d8344eeb3c07ec41040c187087c3",
    "a678fee05d135058a430b15407314d911028ab59df844da3fced1dc772297324",
    "a68eea01aa65f1f068169fcdac621c997957d5801ad373423040752ad68d0f3b",
    "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
    "a8836a6a08a39150ed809ebf0df991cd02139bb796669222f712033e359db538",
    "a89193f3711edf9f829d074196f9847e73291b47a1054afa027e0cdc1a59b836",
    "a8de396ab2fe6ba7178fe92e8bbc64d5bb93483e9bb893937bd3b8e3ec4ba402",
    "b494d2bbdd19ddc7ad1d0e23a29ef09510217e09565bcffddbbb78d8fab2f363",
    "b534977317e02c868751ad75661afd6f9ba777b775d794923fdcfb95eff603e6",
    "b5b6f245a91f79f2a6a5ade94513377b41c11afbc299d94432272c1bbd79ba3c",
    "b7ab24b323db2061eb8c988bdd9389c262f92eedb459b7534171edfec0b03cfa",
    "b899a596c6e0b8530a74e073f4b8c95532a52b5c2f57da7c4e0f9c56461d02be",
    "b8d96e993912d02fdc179e8107b09a10a31e2dd9c1d42b70e1b1d8572f60c5d3",
    "be0a29f7760d9b94111209ca95984c2942d336df8003904bf1200dbaab318fee",
    "bfef60bf7b2aa3d6ab227650402d07e1678a369d9267024b13c426a1a8734b24",
    "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
    "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
    "cd55715056c3822f6ad1b7df23ed07ae8dd0b8787a7dabc7f2c3bfd93019347f",
    "cd63a587aed1d881d626b1e36840ab867d55283eefd21bb9def3f0a3298f3cfd",
    "d3ef2a5db87a473fed69bb194ca8d141b8fa6f0b4810a7493b28abe3c02ec567",
    "d8d7278da44a5d110ddba9452492de2ee4578596d46910d8eb32705649f08598",
    "dbd0cd13842c526698ea9ab0a028ec5567bbf8ad261bce41c8325923079c9c37",
    "dbd58160f6ce8ef95aabbf4b0162ca3cd8499c297023f053dc08ebc994634a96",
    "dfbda1ebab14a7fc20e558db1c7098bdf183a1c1d36fa834df0b65e047b847ff",
    "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
    "ef0ecc97a9e678e23ad77ea341fd81fb27bb2e63608a6556074ca2225ae69330",
    "f3b12862a15f88906530af32a6aa65d8373f3cddea5350f6b92e48c5e8b9b0db",
    "f5e4794acb25ead7631395950085f3871f0c5cb1f38b8cf3bcd5325bd5755136",
    "f8f9b73ba07bc5975d02bb647aaab157c4556320e94f32626668274a781a3592",
    "f97ddf1dce40967440cdb701d0de4cf7e516795788b02b327484299846a3c088",
})
T2_IDENTS = T1_IDENTS | T2_ONLY_IDENTS

T2_ONLY_NGRAMS = frozenset({
    "05abaf6fcf08966013f007b0f6ce98932f4dd8fa1192973a1069d3a19750b701",
    "09b7401ace9d8bb01113ec17e32560c10900d9307bbe99ed14fb769d67dd1870",
    "0c837e009a1d3b6fa951cad746d7e9187ba6e291dc0155fa56662dff68574f60",
    "0e6d30b954c1ab147bbf1b00098711ce5e60cad335356ab73d2668d1ad853257",
    "21129fc9143e72023ccfc0997410d31297104e54be077373932fa969cf01eeeb",
    "25fd8689be60edee438dd816795a81fe09150162bac78c834002d4c74e1a53cd",
    "2abc3036798967bc540da575f72f852360f9b9afdd8d380e184a43309031fef3",
    "2ebbca16c9855859c81aaae23dbb4c2332e046d17ca6c3186fbf50c825874e2c",
    "3e6dae5cf565157b4aa84bb936ecd0344d468a047b6598ba259149c7b87c107e",
    "3f12bf188ed56c20dabb4a89dc5b9d5b1c09746df4e2dfafcc0ed79979432c53",
    "41fa625091c6bd96b36d859cfc63fdf80f7ce2d3edf91b8a62b24c97d537d9b8",
    "423f9402ae45912180a60fca162ef5fba5ff74ef8706bcc971febd6ae5127610",
    "4267c9274f5605ec4963fd75c13c5bce706a06b449a7f0e3ed7408ca15d9b9ab",
    "485153ddea92bbf5d504c4ea9325093bc6d7b8448526cef53db5e7c8ce342254",
    "58af34c503cb43a3200ebb0189404938fdd3a81c9190df8613252a192bc893c7",
    "5ca8713885c0e0a1959a47ccbb3b04acff716f0ff848aeb16fb1a31c67c0bb5f",
    "5ee969c22884105080353a744d69466e843b0691ce4ac7554264a8c374c67634",
    "6a0349ead1a53605baec5198a8b3c26c76e99bcad5c2d59245644fa1f032083b",
    "6ee95734e5f70f51f67cdc97d6f652d2188e61be02cd00806e6f78a5c50c04bb",
    "6f2ad0eeeffc18a3f012fc9b611c4f80cd4c24b480889817d5472e84df12caf3",
    "724abb5eb9005a7b22a7339890fb90af1e3a631f40f3e28915c15e572b508b0e",
    "7592c2fa69ea2ed65f5d7552a39827552b0e1f3d118dd6e61133fe3cae883cbd",
    "7976b72f434cd4bdfd093473a219a94c6f79b8a7b3823b1e53af1a5154afc5af",
    "7a438b7cc338db922cb5cfe97271076ddbd4c34955df920da55494ff2b8018ee",
    "7b8d6935a3db76fdc71a6d11f5474b5e1e617a6f598bf48c0bdde63870f474f7",
    "84049d1faf243d92be5bc4abd3fd9fef8527534f2a89f4af420a735af72c9e8d",
    "840a213f5f03b1b84d5fe7829f16e672d1f7316ee688a4a388139f896dba344e",
    "85884813bc1a5a793df298ba88c63871c529a6ba3f0b9fd88a1fbc737a3a8341",
    "8a6fac9d4f2f8c2b3acea6ccdde4df58c5bf09216d4d6f685f93d114f7a764ac",
    "8ad10d15ae6f2035d5845f7a17bdb350294cd25b8da7be00badc264d9debf271",
    "92c8c846f82364b709a28adfbaccc8650f2f85d16c154593f81f62d91023bece",
    "97f447631cd363bc52f8b5442b51ce2f5a2a17a1ccc6f9f4e2d69c3ef932d966",
    "9f10df2b25e4b9d09f0ba203c5956b92007ae91f7aad5637d068b95c95bc6906",
    "a4e0cdfe956ab737bb1aad610d0cbe2583a101cd46e9e2cfd9985daf0b1e1c6d",
    "a66da16e9e83604f964dd1a05f426da634b780e0e058298a9af72a9a37bd286f",
    "a7e269a430e7612500a6045da3a0450d76f064aac355ef4a56015242ab79a22b",
    "b4eb7338d28f957112749d85ba8d6bcc9715eb4d229db6c26a88d04adf00ffc9",
    "b68938c33eaa0340d824a7f19d06fd902a8e2602bdc202fc24d3f773364e6a94",
    "b88b507d25fc1b7a048fbbba8b5a48ac05e3665da01029e1ed1320875d08a038",
    "b95f3e2299296c583121f8a5ea1ff18b4000100db34d9cec4ad549974e96fda6",
    "bab94a034fe0c3a783faae0ed6a32e003c222275d1f3e228d6cf4c3632a0bb13",
    "bc40a1faa6628d3802a6b85402de7e5893811e70fcfb8200116979cdac8f1d6d",
    "c3a855c25768d80535d5debebe91727748eee6aa8fe464269f521bd5f8477bd0",
    "c75387dca986a52c125d96a68c24c5c9e3ab3ef5052e0f260a3d0b36737855e7",
    "cb5ffd846ed6633e3de2c13b702b90954ea387e17b707d3001f491e524e26070",
    "ceba6becdaceec28cf3fa2d757904f6fefe04cc73dd44c3c9f30e0afcd90c216",
    "d73622e4f29e6ff333c69d5fc9c182d3b9fbab8fcfe91497a878d958a440f728",
    "d885d4ff47b4f44a578779cf7e38afa478d58e6550018d7f4d29a5f0a17f9395",
    "d971ceac90d743488296af6f3a8ef608e001d948331822f457ecb6dc0180d073",
    "e380bf3163cac27cecce5368f61799da8c4fe0199e9bb05344da9911f78c807c",
    "ee6cf829f7463d2b12a2c8474ada8d9c854f4f8f0ba25018d45a70cc6b6b2152",
    "f9ca8d9867d327683845b0646ad94e23bfdeb308001d33e693e73f501a1330c1",
})
T2_NGRAMS = T1_NGRAMS | T2_ONLY_NGRAMS

T2_ONLY_CJK = frozenset({
    "005efafce26346c229c938109402b9249e8c5673656dba3012b667c8bf1c45eb",
    "03007c9cd66e98c0c785c6401007bca8f7b81a908299d6b9432f4aca2d2131ab",
    "0eabca905cc04e46b8ce3f237c160b668d02f01d483ccecd5cdf3a0f8e4b5a7c",
    "1c183e690a9a315e88a7108d5ddba851d404f1690ed9f72e7ebc7fcd7b70e5d7",
    "1f7240b01caa5b62ed54a4c65c99d4812588f163f1474639a102e8606e615ba7",
    "2bd74e636e2cfb65b12d5bdc2bd4e014d15daa754f44f3bc3b94ea21d733101b",
    "367626d3cf7bac7acb2b892a98c385c70d89f26e08625e44d4b862260e7c79a6",
    "382960a6fb936f25087c3336121fd939385827247f33f1efe16d14c62aa4f586",
    "3fd4635543b85da407f070ebde6a72363256379be7b92455a6827cdb88a045cb",
    "3fff01e7c459c81701c808cbbbfa24175750f88e5c44b3a8edf38cf14afbca8f",
    "4aaabc20f64066ace188ce4ff22d89076601d3fcd7a3b0034864d66b256b6319",
    "57bd66debbfd66425454af92274847fc686ad75e414cfaad39f5961479059871",
    "5ebc42ff187987fbaa5b0a22b07d2f92cd2a2a693125c8427559c6248479993a",
    "6387258b9e8f1ca566cdc9fc99a27d44e8d711ea44c5f55c3c310f0950981ee4",
    "6aee505a5119a5554df4245aaf639e0fc019bc01abfb6c5e435b9bd3572aa149",
    "6cf8b9594ce3e65412634e0acc8fcd01e055333c8e00237b5d2baf3b2ff95641",
    "79fe0ace3c52ae7e6d6bc1a95ee1c81d46bf468742eda3763b8529f6b7b2c902",
    "8ddd40218dfecfecf3cd7989f02ef4237d148826f580db0fab82d9a533df51ca",
    "c3addb5e596a0e70446ab7adcb380638d57c2a9bf2b25c84a51399276ce76a2d",
    "c7d671c64fffe3def3209f568a712d399672c55a3e59b2bd24304571b694f919",
    "cb52d5a847adbb19e1ffd6f5b0ee31832ad58059b7967b59c1746d0767aea555",
    "d9e82db8d69e8d44d18b47b602ac8276f16ea2911c27a28e6071f4c1e2be051d",
    "e794aea7c7cf2cbc66fb7fa547063765e48a414b102710a72956d1f0144e66d9",
})
T2_CJK = T1_CJK | T2_ONLY_CJK

T3_ONLY_IDENTS = frozenset({
    "0af600277a6ea71f7e16f50e842fac013392d33d7d20334862ae67d6efdc9eb3",
    "15cbc6ce0423eec1c532b1c2e0ce209870742076d82ac4cb65f8f5f738f6589c",
    "2acf857b8d782f76be273fa5b053bdc96ef70c87ccbc4c43f4b517d0823fc141",
    "2bc8b681f42a32fb46b08f8817670d4691bc437a9979728483fb629741885ec7",
    "33cf664958be8b2221f2f608e6befb14ac42949d2870e0fce7471b3b05e72752",
    "4e8ea16e6482b6735dc3e96093212cf57758e7e3b373e42defe376e9a2d80b1f",
    "5027b881254f8dd50a2fd7940af1f096747d8ada65203736f4076e836300df62",
    "59f350bb802b1abe28c325f1845d145c7b1185335c32d9dd433f172bf46dc321",
    "6210ea4efd9356786c1346d66106dc378445d7e792a8e20d8cc82f53820d63a7",
    "6330bf97c2e8fdae92bd47b45ae4ce7812550d8c67c007bf337a567d2d78564a",
    "659fac591e713b37b0c93434e195aa36aca0499ed224706c447e2e17ddc4a757",
    "6b0da323c1bce9eb2d99670670794a9c2f1662ba71171d3f746423fbf9d139f9",
    "765b1a43f2f3e353f37fb47f2682bb3152ebe4bbff9947fedae30c609c3ccb30",
    "7fb779beea1f6d50aa6f8f9a9ed12d2ef27caa3f6a5f35fb71979b5b634f0667",
    "8094895940c5a1ff53f26b63ca60dbea4711642163c4589aa5933335495696e6",
    "9b925f8c3166e0940d7d9f69e3d2468f032675e9582a46d5897e05f7377c7077",
    "a7fee42da3b323c5c59490bf8203c43788d852a2fe4429766f9c80b0dfb9bffa",
    "b5b6f245a91f79f2a6a5ade94513377b41c11afbc299d94432272c1bbd79ba3c",
    "bfef60bf7b2aa3d6ab227650402d07e1678a369d9267024b13c426a1a8734b24",
    "c47cdd89b7b71dae69d7d7e233668a4176709b0b059f3dfa714b999335281114",
    "cb52babcb5840ff564069421e29bd6322850f6c42f345adcff112ac1a83a93fb",
})
T3_IDENTS = T1_IDENTS | T3_ONLY_IDENTS

T3_ONLY_NGRAMS = frozenset({
    "05abaf6fcf08966013f007b0f6ce98932f4dd8fa1192973a1069d3a19750b701",
    "0e6d30b954c1ab147bbf1b00098711ce5e60cad335356ab73d2668d1ad853257",
    "2abc3036798967bc540da575f72f852360f9b9afdd8d380e184a43309031fef3",
    "2ebbca16c9855859c81aaae23dbb4c2332e046d17ca6c3186fbf50c825874e2c",
    "423f9402ae45912180a60fca162ef5fba5ff74ef8706bcc971febd6ae5127610",
    "4267c9274f5605ec4963fd75c13c5bce706a06b449a7f0e3ed7408ca15d9b9ab",
    "474415b49afe5f2d72c140b42238c5bf491fc6a381f846ffdd71468f0764a60b",
    "485153ddea92bbf5d504c4ea9325093bc6d7b8448526cef53db5e7c8ce342254",
    "58af34c503cb43a3200ebb0189404938fdd3a81c9190df8613252a192bc893c7",
    "612b3477f3bce0c6b447e4fbfb180b770c1626dfd77c9ad923b695a69d8ce8d6",
    "687baa753e9a1f2f3fb8168ece94610144e2ad45551a8a93eb2555d3f98e441e",
    "724abb5eb9005a7b22a7339890fb90af1e3a631f40f3e28915c15e572b508b0e",
    "84049d1faf243d92be5bc4abd3fd9fef8527534f2a89f4af420a735af72c9e8d",
    "840a213f5f03b1b84d5fe7829f16e672d1f7316ee688a4a388139f896dba344e",
    "8a6fac9d4f2f8c2b3acea6ccdde4df58c5bf09216d4d6f685f93d114f7a764ac",
    "a66da16e9e83604f964dd1a05f426da634b780e0e058298a9af72a9a37bd286f",
    "b68938c33eaa0340d824a7f19d06fd902a8e2602bdc202fc24d3f773364e6a94",
    "b88b507d25fc1b7a048fbbba8b5a48ac05e3665da01029e1ed1320875d08a038",
    "bc40a1faa6628d3802a6b85402de7e5893811e70fcfb8200116979cdac8f1d6d",
    "c75387dca986a52c125d96a68c24c5c9e3ab3ef5052e0f260a3d0b36737855e7",
    "c799d4ca8cb3cd0e64af934153e08567ed6113d17bb2b467e05e8f1584e65b1a",
    "cb5ffd846ed6633e3de2c13b702b90954ea387e17b707d3001f491e524e26070",
    "d885d4ff47b4f44a578779cf7e38afa478d58e6550018d7f4d29a5f0a17f9395",
    "df85e3641ae800743958e80ba97a08f94c44054f532c391bf4d98e1fde51f4fc",
})
T3_NGRAMS = T1_NGRAMS | T3_ONLY_NGRAMS

T3_ONLY_CJK = frozenset({
    "005efafce26346c229c938109402b9249e8c5673656dba3012b667c8bf1c45eb",
    "2bd74e636e2cfb65b12d5bdc2bd4e014d15daa754f44f3bc3b94ea21d733101b",
    "382960a6fb936f25087c3336121fd939385827247f33f1efe16d14c62aa4f586",
    "3fd4635543b85da407f070ebde6a72363256379be7b92455a6827cdb88a045cb",
    "4aaabc20f64066ace188ce4ff22d89076601d3fcd7a3b0034864d66b256b6319",
    "5ebc42ff187987fbaa5b0a22b07d2f92cd2a2a693125c8427559c6248479993a",
    "6387258b9e8f1ca566cdc9fc99a27d44e8d711ea44c5f55c3c310f0950981ee4",
    "cb52d5a847adbb19e1ffd6f5b0ee31832ad58059b7967b59c1746d0767aea555",
})
T3_CJK = T1_CJK | T3_ONLY_CJK

# Strictly isolated underscore allowlists: Tier 2 (public surface, narrow 5 public APIs)
# vs Tier 3 (.py comments/docstrings/raises, adds Class B runtime symbols).
T2_ALLOW_UNDERSCORE_TOKENS = frozenset({
    "apply_image_cas",
    "apply_sol_on_pipe",
    "cas_strength",
    "sol_config",
    "solconfig",
})
T3_ALLOW_UNDERSCORE_TOKENS = T2_ALLOW_UNDERSCORE_TOKENS | frozenset({
    _u("617564696f5f63726f73735f617474656e74696f6e5f64696d"),
    _u("5f656e67696e655f737570706f7274735f747261636b365f6176"),
    _u("737570706f7274735f747261636b36"),
    _u("747261636b365f656e67696e65"),
    _u("6d696e696d61785f68335f747261636b36"),
    _u("736f6c5f616c69676e6564"),
    _u("736f6c5f766165"),
    _u("6477645f706978656c5f726566696e6572"),
    _u("6477645f6c6567616c5f6f757465725f7772617070657273"),
})

# ---------------------------------------------------------------------------
# Compiled structural regexes (constructed dynamically so source never self-matches)
# ---------------------------------------------------------------------------

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
HTML_TAG_RE = re.compile(r"<[^>]+>", re.S)
UNDERSCORE_EM_RE = re.compile(r"(?<![A-Za-z0-9_])_{1,3}|_{1,3}(?![A-Za-z0-9_])")
PUB_ST_RANK_RE = re.compile(
    r"(?<=[_-])r(?:" + "128" + "|" + "32" + r")(?=(?:[_-][a-z0-9]+)*\.safetensors\b)",
    re.I,
)
PUB_ST_FMT_RE = re.compile(
    r"(?<!as" + "ym[_-])(?<=[_-])" + "w4" + "a8" + r"(?=(?:[_-][a-z0-9]+)*\.safetensors\b)",
    re.I,
)
IDENT_RE = re.compile(r"\.?[a-z0-9][a-z0-9_.-]*[a-z0-9]|[a-z0-9]+")
SPLIT_WORD_RE = re.compile(r"[a-z0-9]+")
CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")

PERSONAL_PATH_RE = re.compile(
    r"(?:/" + r"(?:ho" + r"me|Us" + r"ers|me" + r"dia|mn" + r"t)/|"
    r"/ro" + r"ot/q" + r"f-|"
    r"[A-Za-z]:[\\/]+Us" + r"ers[\\/]+)"
)
PRIVATE_SRC_EXT_RE = re.compile(
    r"\b[A-Za-z0-9_/-]+\.(?:" + "c" + r"pp|cc|cxx|cu|cuh|hpp|go)\b"
)
DRAFT_PLACEHOLDER_RE = re.compile(
    r"PEND" + r"ING\s+MAINT" + r"AINER\s+CONFIR" + r"MATION", re.I
)
PRIVATE_GH_URL_RE = re.compile(
    r"(?:https?://gi" + r"thub\.com/|git@gi" + r"thub\.com:)QuantFunc/"
    r"(?!ComfyUI-QuantFunc\b|Quantfunc-Python-SDK\b)[A-Za-z0-9_.-]+",
    re.I,
)
NON_CPP_RE = re.compile(
    r"(?:\bnon-" + "c" + r"\+\+|(?<![A-Za-z0-9_])" + "c" + r"\+\+\s+connector\b|"
    r"\u975e\s*" + "c" + r"\+\+|(?<![A-Za-z0-9_])" + "c" + r"\+\+\s*\u8def\u5f84\u8fde\u63a5\u5668)",
    re.I,
)
CAS_DEFAULT_DOC_RE = re.compile(
    r"(?:\b" + "cas" + r"\b[^.\n]{0,35}0[.,]12|" + "cas"
    + r"[-_ ]strength[^.\n]{0,16}0[.,]12|apply_image_" + "cas" + r"\([^)\n]*0[.,]12)",
    re.I,
)
BACKTICK_PY_RE = re.compile(r"`([A-Za-z0-9_./-]+\.py)`")
AUTH_WEB_JS_FILES = (
    "web/quantfunc_auth_guidance.js",
    "web/quantfunc_api_key.js",
)
AUTH_OPSEC_RE = re.compile(
    "(?:"
    + "qf-" + "lic-" + "v2" + "|"
    + "qf-" + "machine-" + "gpu-" + "v1" + "|"
    + r"\.qf_" + "license" + "|"
    + "qf_" + "license_" + "path" + "|"
    + "6-" + "dig" + "it" + "|"
    + "ac" + "count " + "uid" + "|"
    + "uid-" + "bound" + "|"
    + "not " + "api_" + "key" + "|"
    + "ed" + "25519" + "|"
    + "bin" + "ding_" + "epoch" + "|"
    + "lea" + "se_" + "seq" + "|"
    + "wrap" + "ped_" + "seed"
    + ")",
    re.I,
)

UI_SOURCE_FILES = (
    "__init__.py",
    "qf_cond_select.py",
    "qf_face_detect.py",
    "qf_face_id.py",
    "qf_region_refine.py",
    "qf_multigpu.py",
    "qf_pssr.py",
    "qf_openh3_regenerate.py",
    "qf_vsr_common.py",
    "qf_vsr_seedvr2.py",
    "qf_vsr_relayvsr.py",
    "qf_vsr_flashvsr.py",
    "qf_internal/vsr/kandinsky_sr.py",
    "qf_h3_progressive_sampler.py",
    "qf_h3_vae.py",
    "qf_fast_vae.py",
    "qf_fast_clip.py",
    "qf_h3_flex_scheduler.py",
    "qf_h3_latent_upscaler.py",
    "qf_video_resolution.py",
    "qf_h3_conditioning.py",
    "qf_ideogram46_modelpatcher.py",
    "qf_internal/nodes/save_video_node.py",
    "qf_unload.py",
)
DEFAULT_RAISE_EXC_NAMES = frozenset({
    "ValueError",
    "RuntimeError",
    "UnsupportedFormatError",
    "DataIntegrityError",
    "UsageError",
    "NotImplementedError",
})
CANONICAL_LINKS = (
    "https://www.quantfunc.com/",
    "https://www.quantfunc.com/docs/comfyui",
    "https://www.quantfunc.com/docs/python-sdk",
    "https://www.quantfunc.com/methodology",
)
LEGAL_URLS = (
    "https://www.quantfunc.com/terms",
    "https://www.quantfunc.com/privacy",
)
LEGAL_ENTITY = "MYNDEER LLC"
SECURITY_EMAIL = "quantfunc@myndeer.net"
FORBIDDEN_MARKETING_URLS = (
    "https://www.quantfunc.com/pri" + "cing",
    "https://www.quantfunc.com/play" + "ground",
)


def _normalize_views(
    text: str,
    *,
    mask_safetensors: bool,
    strip_html: bool = True,
) -> tuple[str, ...]:
    if strip_html:
        raw_views = (
            HTML_TAG_RE.sub(" ", HTML_COMMENT_RE.sub(" ", text)),
            HTML_TAG_RE.sub("", HTML_COMMENT_RE.sub("", text)),
        )
    else:
        raw_views = (text,)
    out: list[str] = []
    for raw in raw_views:
        v = raw.replace("`", "").replace("*", "")
        v = UNDERSCORE_EM_RE.sub("", v)
        if mask_safetensors:
            v = PUB_ST_RANK_RE.sub("<pub_r>", v)
            v = PUB_ST_FMT_RE.sub("<pub_f>", v)
        if v not in out:
            out.append(v)
    return tuple(out)


def scan_five_channels(
    text: str,
    *,
    idents: frozenset[str],
    ngrams: frozenset[str],
    cjk: frozenset[str],
    allow_underscore: frozenset[str] = frozenset(),
    mask_safetensors: bool = False,
    check_substr: bool = True,
    substr_by_len: dict[int, frozenset[str]] | None = None,
    substr_min_len: int = 4,
    substr_max_len: int = 24,
    enable_split_ngrams: bool = True,
    cjk_max_len: int = 8,
    check_non_cpp: bool = False,
    check_cas_default_doc: bool = False,
    strip_html: bool = True,
) -> list[str]:
    hits: list[str] = []
    allow_re = None
    if allow_underscore:
        pat = "|".join(re.escape(w) for w in sorted(allow_underscore, key=len, reverse=True))
        allow_re = re.compile(rf"(?<![a-z0-9_])(?:{pat})(?![a-z0-9_])")
    sub_map = T2_SUBSTR_BY_LEN if substr_by_len is None else substr_by_len
    active_substr_items = tuple(
        (L, hset)
        for L, hset in sorted(sub_map.items())
        if substr_min_len <= L <= substr_max_len
    )

    for view in _normalize_views(text, mask_safetensors=mask_safetensors, strip_html=strip_html):
        if check_non_cpp:
            m = NON_CPP_RE.search(view)
            if m:
                hits.append(f"non_cpp:{m.group(0)!r}")
        if check_cas_default_doc:
            m = CAS_DEFAULT_DOC_RE.search(view)
            if m:
                hits.append(f"cas_doc:{m.group(0)!r}")
        low = view.lower()
        for tok in IDENT_RE.findall(low):
            bare = tok.lstrip(".")
            if tok in allow_underscore or bare in allow_underscore:
                continue
            if _sha(tok) in idents or _sha(bare) in idents:
                hits.append(f"ident:{_sha(tok)[:12]}")
            if check_substr and active_substr_items and len(bare) >= substr_min_len:
                blen = len(bare)
                for L, hset in active_substr_items:
                    if L > blen:
                        break
                    for i in range(blen - L + 1):
                        sub = bare[i : i + L]
                        if _sha(sub) in hset:
                            hits.append(f"substr:{_sha(sub)[:12]}")
        if enable_split_ngrams:
            masked = allow_re.sub(" ", low) if allow_re is not None else low
            words = SPLIT_WORD_RE.findall(masked)
            wlen = len(words)
            for i in range(wlen):
                for n in (1, 2, 3):
                    if i + n <= wlen:
                        phrase = " ".join(words[i : i + n])
                        if _sha(phrase) in ngrams:
                            hits.append(f"ngram:{_sha(phrase)[:12]}")
        if cjk and cjk_max_len >= 2:
            for run in CJK_RUN_RE.findall(view):
                rlen = len(run)
                for n in range(2, min(cjk_max_len, rlen) + 1):
                    for i in range(rlen - n + 1):
                        seg = run[i : i + n]
                        if _sha(seg) in cjk:
                            hits.append(f"cjk:{_sha(seg)[:12]}")
    return sorted(set(hits))


def _list_repo_files(root: Path) -> list[str]:
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=str(root),
            capture_output=True,
            check=True,
        )
        rels = {
            f
            for f in proc.stdout.decode("utf-8", "replace").split("\0")
            if f and (root / f).is_file()
        }
        if (root / _SELF_REL).is_file():
            rels.add(_SELF_REL)
        return sorted(rels)
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__")]
        for fn in filenames:
            rel = Path(dirpath, fn).relative_to(root).as_posix()
            out.append(rel)
    return sorted(out)


def _extract_string_exprs(node: ast.AST, *, extract_fstrings: bool = True) -> list[str]:
    out: list[str] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        out.append(node.value)
    elif isinstance(node, ast.JoinedStr):
        if extract_fstrings:
            parts = [
                v.value for v in node.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            ]
            if parts:
                out.append(" ".join(parts))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_string_exprs(node.left, extract_fstrings=extract_fstrings)
        right = _extract_string_exprs(node.right, extract_fstrings=extract_fstrings)
        if len(left) == 1 and len(right) == 1:
            out.append(left[0] + right[0])
        else:
            out.extend(left)
            out.extend(right)
    else:
        for ch in ast.iter_child_nodes(node):
            out.extend(_extract_string_exprs(ch, extract_fstrings=extract_fstrings))
    return out


def _exc_name(expr: ast.AST) -> str:
    if isinstance(expr, ast.Call):
        expr = expr.func
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


def check_tier1(
    root: Path,
    *,
    personal_path_re: re.Pattern[str] | None = None,
    whole_file_exempt_text_encoding: bool = False,
) -> list[str]:
    errs: list[str] = []
    path_re = personal_path_re or PERSONAL_PATH_RE
    for rel in _list_repo_files(root):
        if rel.startswith("bin/tokenizers/") or Path(rel).suffix.lower() in _BIN_EXTS:
            continue
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for lno, line in enumerate(txt.splitlines(), 1):
            if path_re.search(line):
                is_exempt = (
                    (rel == "tests/text_encoding_test.py")
                    if whole_file_exempt_text_encoding
                    else (rel == "tests/text_encoding_test.py" and "_CONSOLE_PATH =" in line)
                )
                if not is_exempt:
                    errs.append(f"T1-path {rel}:{lno}")
            if PRIVATE_SRC_EXT_RE.search(line):
                errs.append(f"T1-ext {rel}:{lno}")
            if DRAFT_PLACEHOLDER_RE.search(line):
                errs.append(f"T1-draft {rel}:{lno}")
            if PRIVATE_GH_URL_RE.search(line):
                errs.append(f"T1-gh {rel}:{lno}")
        hits = scan_five_channels(
            txt,
            idents=T1_IDENTS,
            ngrams=T1_NGRAMS,
            cjk=T1_CJK,
            allow_underscore=frozenset(),
            mask_safetensors=False,
            check_substr=False,
            check_non_cpp=False,
        )
        if hits:
            errs.append(f"T1-hash {rel}: {hits}")
    return errs


_RUNTIME_DEPS_PACKAGING_DOCS = frozenset({
    "docs/RUNTIME_DEPS_INSTALL.md",
    "skills/quantfunc_install/SKILL.md",
    "skills/quantfunc_update/SKILL.md",
})
_RUNTIME_DEPS_PACKAGING_HASHES = frozenset({
    "3d95cd82d448c58fff35c3a3cbf124ce4e385adb3de5222cf3e776fd29e21bf9",
    "6c98d71b59f181dca6e99e7a56b80d95d73aa0b1be9687da225b2cd478d983d9",
    "eaa39896ef3ba6feaf79d4e1fc02475ba4cb7cab92d9f51965cb30cbd2dbe750",
})


def _pub_doc_paths(root: Path) -> list[str]:
    """Return ordered public-facing documentation and root metadata paths relative to repo root."""
    pub_docs = [
        "README.md",
        "README_zh.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "THIRD_PARTY_NOTICES.md",
        "LICENSE",
        ".gitignore",
        "requirements.txt",
        "example_workflows/assets/README.md",
    ]
    for sub in ("docs", "benchmarks"):
        sub_dir = root / sub
        if sub_dir.is_dir():
            for dp in sorted(sub_dir.glob("*.md")):
                pub_docs.append(dp.relative_to(root).as_posix())
    skills_dir = root / "skills"
    if skills_dir.is_dir():
        for sp in sorted(skills_dir.rglob("*.md")):
            pub_docs.append(sp.relative_to(root).as_posix())
    return pub_docs


def check_tier2(
    root: Path,
    *,
    t2_allow: frozenset[str] | None = None,
    substr_min_len: int = 4,
    substr_max_len: int = 24,
    enable_split_ngrams: bool = True,
    cjk_max_len: int = 8,
    check_non_cpp: bool = True,
    check_cas_default_doc: bool = True,
    strip_html: bool = True,
    extract_nested_tooltips: bool = True,
    skip_docs: frozenset[str] = frozenset(),
) -> list[str]:
    errs: list[str] = []
    allow = T2_ALLOW_UNDERSCORE_TOKENS if t2_allow is None else t2_allow
    runtime_deps_idents = T2_IDENTS - _RUNTIME_DEPS_PACKAGING_HASHES
    runtime_deps_substr = {
        length: rem
        for length, hset in T2_SUBSTR_BY_LEN.items()
        if (rem := hset - _RUNTIME_DEPS_PACKAGING_HASHES)
    }

    def _scan_pub(label: str, text: str, *, allow_runtime_deps_hashes: bool = False) -> None:
        hits = scan_five_channels(
            text,
            idents=runtime_deps_idents if allow_runtime_deps_hashes else T2_IDENTS,
            ngrams=T2_NGRAMS,
            cjk=T2_CJK,
            allow_underscore=allow,
            mask_safetensors=True,
            check_substr=True,
            substr_by_len=runtime_deps_substr if allow_runtime_deps_hashes else T2_SUBSTR_BY_LEN,
            substr_min_len=substr_min_len,
            substr_max_len=substr_max_len,
            enable_split_ngrams=enable_split_ngrams,
            cjk_max_len=cjk_max_len,
            check_non_cpp=check_non_cpp,
            check_cas_default_doc=check_cas_default_doc,
            strip_html=strip_html,
        )
        if hits:
            errs.append(f"T2-scan {label}: {hits}")

    pub_docs = _pub_doc_paths(root)

    for rel in pub_docs:
        if rel in skip_docs:
            continue
        p = root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        _scan_pub(rel, txt, allow_runtime_deps_hashes=(rel in _RUNTIME_DEPS_PACKAGING_DOCS))
        if rel.endswith(".md") or rel == "LICENSE":
            for bad_url in FORBIDDEN_MARKETING_URLS:
                if bad_url in txt:
                    errs.append(f"T2-forbidden-url {rel}")
        if rel in ("SECURITY.md", "docs/NETWORK.md"):
            for m in BACKTICK_PY_RE.finditer(txt):
                cand = m.group(1)
                if not ((root / cand).is_file() or (root / "scripts" / cand).is_file()):
                    errs.append(f"T2-missing-py-ref {rel}: {cand}")

    sec_p = root / "SECURITY.md"
    if sec_p.is_file():
        sec_txt = sec_p.read_text(encoding="utf-8")
        for req in (SECURITY_EMAIL, LEGAL_ENTITY, *LEGAL_URLS):
            if req not in sec_txt:
                errs.append(f"T2-legal SECURITY.md missing {req}")
    lic_p = root / "LICENSE"
    if lic_p.is_file():
        lic_txt = lic_p.read_text(encoding="utf-8")
        for req in (LEGAL_ENTITY, *LEGAL_URLS):
            if req not in lic_txt:
                errs.append(f"T2-legal LICENSE missing {req}")
    for rm in ("README.md", "README_zh.md"):
        rm_p = root / rm
        if rm_p.is_file():
            rm_txt = rm_p.read_text(encoding="utf-8")
            for link in CANONICAL_LINKS:
                if link not in rm_txt:
                    errs.append(f"T2-seo {rm} missing {link}")

    cfg_dir = root / "configs"
    if cfg_dir.is_dir():
        for cp in sorted(cfg_dir.glob("*/qf_native.json")):
            data = json.loads(cp.read_text(encoding="utf-8"))
            txt = "\n".join(str(data.get(k, "")) for k in ("display", "notes"))
            _scan_pub(cp.relative_to(root).as_posix(), txt)

    wf_dir = root / "example_workflows"
    if wf_dir.is_dir():
        for wp in sorted(wf_dir.glob("*.json")):
            rel = wp.relative_to(root).as_posix()
            data = json.loads(wp.read_text(encoding="utf-8"))
            for node in data.get("nodes", []):
                if node.get("type") != "MarkdownNote":
                    continue
                wv = node.get("widgets_values") or []
                w0 = wv[0] if wv else ""
                if "widgets_values_named" in node:
                    wn = (node.get("widgets_values_named") or {}).get("text")
                    if wn != w0:
                        errs.append(f"T2-workflow-desync {rel}")
                    if isinstance(wn, str):
                        _scan_pub(f"{rel}#named", wn)
                if isinstance(w0, str):
                    _scan_pub(rel, w0)

    for rel in UI_SOURCE_FILES:
        up = root / rel
        if not up.is_file():
            continue
        tree = ast.parse(up.read_text(encoding="utf-8"))
        ui_strs: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                if any(nm in ("DESCRIPTION", "OUTPUT_TOOLTIPS") for nm in names) and node.value is not None:
                    ui_strs.extend(_extract_string_exprs(node.value))
            elif extract_nested_tooltips and isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == "tooltip" and v is not None:
                        ui_strs.extend(_extract_string_exprs(v))
        if ui_strs:
            _scan_pub(f"UI:{rel}", "\n".join(ui_strs))

    for rel in AUTH_WEB_JS_FILES:
        jp = root / rel
        if not jp.is_file():
            continue
        jtxt = jp.read_text(encoding="utf-8")
        _scan_pub(rel, jtxt)
        for bad_url in FORBIDDEN_MARKETING_URLS:
            if bad_url in jtxt:
                errs.append(f"T2-forbidden-url {rel}")
        if AUTH_OPSEC_RE.search(jtxt):
            errs.append(f"T2-auth-opsec {rel}")

    return errs


def check_auth_opsec(root: Path) -> list[str]:
    """Verify user-visible Python auth texts, docstrings, web JS, public docs, and region refine omit banned internals."""
    errs: list[str] = []
    has_internal = (root / "qf_internal").is_dir()
    for rel in (*AUTH_WEB_JS_FILES, "qf_api_key.py", "qf_region_refine.py", *_pub_doc_paths(root)):
        p = root / rel
        if not p.is_file():
            continue
        txt = (
            read_logical_source(root, rel)
            if has_internal and rel in LEGACY_TO_SUBMODULES
            else p.read_text(encoding="utf-8")
        )
        if AUTH_OPSEC_RE.search(txt):
            errs.append(f"AuthOpSec:{rel}")
    eng_paths = [root / "qf_engine.py"]
    if has_internal:
        eng_paths.extend(root / sub for sub in LEGACY_TO_SUBMODULES.get("qf_engine.py", ()))
    seen_eng_errs: set[str] = set()
    for eng_p in eng_paths:
        if not eng_p.is_file():
            continue
        eng_tree = ast.parse(eng_p.read_text(encoding="utf-8"))
        for node in eng_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "resolve_license_path",
                "_format_license_auth_error",
                "_sync_native_auth_config",
                "enforce_multigpu_entitlement",
            ):
                doc = ast.get_docstring(node) or ""
                if AUTH_OPSEC_RE.search(doc):
                    seen_eng_errs.add(f"AuthOpSec:qf_engine.py:{node.name}.__doc__")
                if node.name == "_format_license_auth_error":
                    for s_expr in _extract_string_exprs(node):
                        if AUTH_OPSEC_RE.search(s_expr):
                            seen_eng_errs.add("AuthOpSec:qf_engine.py:_format_license_auth_error")
                            break
    errs.extend(sorted(seen_eng_errs))
    return errs


def check_tier3(
    root: Path,
    *,
    raise_exc_names: frozenset[str] | None = None,
    extract_fstrings: bool = True,
    substr_min_len: int = 4,
    enable_split_ngrams: bool = True,
    cjk_max_len: int = 8,
    check_non_cpp: bool = True,
) -> list[str]:
    errs: list[str] = []
    exc_names = DEFAULT_RAISE_EXC_NAMES if raise_exc_names is None else raise_exc_names
    for rel in _list_repo_files(root):
        if not rel.endswith(".py") or rel.startswith("bin/tokenizers/"):
            continue
        p = root / rel
        if not p.is_file():
            continue
        src = p.read_text(encoding="utf-8")
        segments: list[tuple[int, str, str]] = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                segments.append((tok.start[0], "comment", tok.string))
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    dn = node.body[0].value
                    segments.append((dn.lineno, "doc", dn.value))
            elif isinstance(node, ast.Raise) and node.exc is not None:
                if _exc_name(node.exc) in exc_names:
                    for s in _extract_string_exprs(node.exc, extract_fstrings=extract_fstrings):
                        segments.append((node.lineno, "raise", s))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                for kw in node.keywords:
                    if kw.arg == "help":
                        for s in _extract_string_exprs(kw.value, extract_fstrings=extract_fstrings):
                            segments.append((node.lineno, "help", s))
        for lno, kind, seg in segments:
            hits = scan_five_channels(
                seg,
                idents=T3_IDENTS,
                ngrams=T3_NGRAMS,
                cjk=T3_CJK,
                allow_underscore=T3_ALLOW_UNDERSCORE_TOKENS,
                mask_safetensors=False,
                check_substr=True,
                substr_by_len=T3_SUBSTR_BY_LEN,
                substr_min_len=substr_min_len,
                enable_split_ngrams=enable_split_ngrams,
                cjk_max_len=cjk_max_len,
                check_non_cpp=check_non_cpp,
                check_cas_default_doc=True,
            )
            if hits:
                errs.append(f"T3-{kind} {rel}:{lno}: {hits}")
    return errs


# ---------------------------------------------------------------------------
# Runtime hex-encoded fixtures (zero plaintext sensitive terms in source)
# ---------------------------------------------------------------------------

_FX = {
    "linux_home": "2f686f6d652f616c6963652f70726f6a6563742f6d6f64656c2e62696e",
    "linux_media": "2f6d656469612f616c6963652f446174612f436f6d66795549",
    "linux_mnt": "2f6d6e742f632f55736572732f616c696365",
    "macos_users": "2f55736572732f616c6963652f4465736b746f70",
    "ctr_root": "2f726f6f742f71662d636f6d66792d6e61742f436f6d66795549",
    "win_fwd": "433a2f55736572732f616c6963652f436f6d66795549",
    "win_single": "433a5c55736572735c616c6963655c436f6d66795549",
    "win_double": "433a5c5c55736572735c5c616c6963655c5c436f6d66795549",
    "cpp_file": "73656520666f6f2e63707020666f722064657461696c73",
    "go_file": "736565206d6f64656c732f6261722e676f20666f722064657461696c73",
    "cu_file": "6b65726e656c5f696d706c2e6375",
    "hpp_file": "696e636c7564652f6865616465725f707269762e687070",
    "draft": "50454e44494e47204d41494e5441494e455220434f4e4649524d4154494f4e",
    "gh_upper": "68747470733a2f2f6769746875622e636f6d2f5155414e5446554e432f5365637265745265706f",
    "gh_ssh": "676974406769746875622e636f6d3a5175616e7446756e632f7175616e7466756e632d7365727665722e676974",
    "gh_pub_comfy": "68747470733a2f2f6769746875622e636f6d2f5175616e7446756e632f436f6d667955492d5175616e7446756e63",
    "gh_pub_sdk": "68747470733a2f2f6769746875622e636f6d2f5175616e7446756e632f5175616e7466756e632d507974686f6e2d53444b",
    "t1_machine": "4d65617375726564206f6e20e8bf9ce7a88b2d626f78",
    "t1_codes": [
        "64656c74612d6372",
        "66356237356532",
        "77342d33",
        "74657374732d3037",
        "77616e2d616c69676e",
        "73656c662d6372",
    ],
    "html_comment": "6b65793c212d2d2073706c6974202d2d3e6d6170",
    "html_tag": "723c623e3132383c2f623e",
    "md_deco": "605f6b65792d6d61705f60",
    "under_a": "32344c5f536f6c",
    "under_b": "617564696f5f63726f73735f617474656e74696f6e",
    "t2_internal_unders": [
        "7068335f696d616765",
        "7068335f766974",
        "71665f696d6167655f636173",
        "71665f696d6167655f6361732e7079",
        "6361735f6c756d615f636f72696e67",
        "6477645f706978656c5f726566696e6572",
        "736f6c5f766165",
        "617564696f5f63726f73735f617474656e74696f6e5f64696d",
    ],
    "cross_line_3g": "494e543820617564696f0a63726f73732d617474656e74696f6e",
    "cjk_7": "e4bf9de68aa4e8afade99fb3e4baa4e58f89e6b3a8e6848fe58a9be7b2bee5baa6",
    "cjk_5": "e69cace59cb0e5bca0e9878fe5908de698a0e5b084e7bc93e5ad98",
    "dot_a": "2e6465765f6c69625f6c6f636b",
    "dot_b": "2e71665f706169725f6964",
    "dot_c": "282e777363616c657329",
    "fmt_a": "6173796d5f77346138",
    "non_cpp": "6e6f6e2d432b2b",
    "cpp_conn": "432b2b20636f6e6e6563746f72",
    "zh_non_cpp": "e99d9e20432b2b",
    "zh_cpp_conn": "432b2b20e8b7afe5be84e8bf9ee68ea5e599a8",
    "zh_tight_cpp_conn": "e59088e6b395432b2be8b7afe5be84e8bf9ee68ea5e599a8",
    "cas_doc_call": "6170706c795f696d6167655f63617328737472656e6774683d302e313229",
    "cas_doc_cli": "2d2d6361732d737472656e67746820302e3132",
    "ghost_py": "536565206067686f73745f6d6f642e70796020666f722064657461696c732e",
    "pricing_url": "68747470733a2f2f7777772e7175616e7466756e632e636f6d2f70726963696e67",
    "playground_url": "68747470733a2f2f7777772e7175616e7466756e632e636f6d2f706c617967726f756e64",
    "cjk_lora_ok": "28412c422920e4bd8ee7a7a9e5afb9",
    "asym_st": [
        "6173796d5f773461382e7361666574656e736f7273",
        "6173796d5f773461385f696e74382e7361666574656e736f7273",
    ],
    "smug_shorts": [
        "6d79737664715f723132382e7361666574656e736f7273",
        "6d795f737664715f723132382e7361666574656e736f7273",
        "6d7976697433645f723132382e7361666574656e736f7273",
        "6d795f76697433645f723132382e7361666574656e736f7273",
        "6d795f76697432645f7233322e7361666574656e736f7273",
    ],
    "smug_longs": [
        "6d79666964656c69747966785f723132382e7361666574656e736f7273",
        "666f6f5f6b65796d61705f7233322e7361666574656e736f7273",
        "6d795f6465765f6c69625f6c6f636b5f723132382e7361666574656e736f7273",
        "6d795f71665f706169725f69645f723132382e7361666574656e736f7273",
        "6d795f6c69626375626c61735f723132382e7361666574656e736f7273",
        "6d797068335f696d6167655f723132382e7361666574656e736f7273",
        "6d796477645f706978656c5f726566696e65725f723132382e7361666574656e736f7273",
    ],
    "smug_phrase": "66616b655f32346c5f736f6c5f723132382e7361666574656e736f7273",
    "bare_r128": "757365207231323820636865636b706f696e74",
    "bare_r32": "7573652072333220636865636b706f696e74",
    "t3_doc": "32344c20536f6c20766964656f206465636f646572",
    "t3_refiner_fstr": "626164207b7066787d2068332d766964656f2d76616520445744206b6579",
    "t3_noncpp_fstr": "626164207b787d206e6f6e2d432b2b20636f6e6e6563746f72",
    "t3_packed_err": "7061636b656420282e717765696768742f2e777363616c6573292072656a6563746564",
    "t3_vae_err": "536f6c2056414520646f6573206e6f7420737570706f7274206d6f6465",
    "t3_help": "434153207368617270656e696e6720737472656e677468",
    "ui_canary": "32342d6c6179657220536f6c20616363656c657261746f72",
}


def _make_minimal_public_tree(base: Path) -> Path:
    (base / "docs").mkdir(parents=True, exist_ok=True)
    (base / "benchmarks").mkdir(parents=True, exist_ok=True)
    (base / "configs" / "demo").mkdir(parents=True, exist_ok=True)
    (base / "example_workflows").mkdir(parents=True, exist_ok=True)
    (base / "tests").mkdir(parents=True, exist_ok=True)
    (base / "qf_engine.py").write_text("# clean\n", encoding="utf-8")
    (base / "README.md").write_text("\n".join(CANONICAL_LINKS) + "\n", encoding="utf-8")
    (base / "README_zh.md").write_text("\n".join(CANONICAL_LINKS) + "\n", encoding="utf-8")
    (base / "CHANGELOG.md").write_text("Clean release notes.\n", encoding="utf-8")
    (base / "THIRD_PARTY_NOTICES.md").write_text("Clean notices.\n", encoding="utf-8")
    (base / "benchmarks" / "README.md").write_text("Clean benchmarks.\n", encoding="utf-8")
    (base / "SECURITY.md").write_text(
        f"{SECURITY_EMAIL}\n{LEGAL_ENTITY}\n" + "\n".join(LEGAL_URLS) + "\nSee `qf_engine.py`.\n",
        encoding="utf-8",
    )
    (base / "LICENSE").write_text(
        f"{LEGAL_ENTITY}\n" + "\n".join(LEGAL_URLS) + "\n",
        encoding="utf-8",
    )
    (base / "docs" / "NETWORK.md").write_text("Offline policy.\n", encoding="utf-8")
    (base / "docs" / "checkpoint-convert.md").write_text(
        "Native connector paths and lightweight / standard video VAEs.\n",
        encoding="utf-8",
    )
    (base / "configs" / "demo" / "qf_native.json").write_text(
        json.dumps({"display": "Demo", "notes": "Clean config note."}),
        encoding="utf-8",
    )
    wf = {
        "nodes": [
            {
                "id": 1,
                "type": "MarkdownNote",
                "widgets_values": ["Clean workflow note."],
                "widgets_values_named": {"text": "Clean workflow note."},
            }
        ]
    }
    (base / "example_workflows" / "demo.json").write_text(json.dumps(wf), encoding="utf-8")
    return base


def _write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    hdr = {}
    blob = bytearray()
    for name, raw in tensors.items():
        start = len(blob)
        blob.extend(raw)
        hdr[name] = {"dtype": "U8", "shape": [len(raw)], "data_offsets": [start, len(blob)]}
    raw_hdr = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blob))


class PublicOpsecIpHygieneTests(unittest.TestCase):
    # A15: real repo passes all tiers + hash integrity + self zero-exemption & zero-plaintext check
    def test_real_repo_passes_all_tiers(self):
        all_tables = (
            T1_IDENTS, T1_NGRAMS, T1_CJK, SUBSTR_HASHES,
            *T2_SUBSTR_BY_LEN.values(),
            *T3_SUBSTR_BY_LEN.values(),
            T2_IDENTS, T2_NGRAMS, T2_CJK,
            T3_IDENTS, T3_NGRAMS, T3_CJK,
            _RUNTIME_DEPS_PACKAGING_HASHES,
        )
        for tbl in all_tables:
            self.assertGreater(len(tbl), 0)
            for digest in tbl:
                self.assertRegex(digest, _HEX64_RE)

        self.assertEqual(check_tier1(PLUGIN_ROOT), [])
        self.assertEqual(check_tier2(PLUGIN_ROOT), [])
        self.assertEqual(check_tier3(PLUGIN_ROOT), [])
        self.assertEqual(check_auth_opsec(PLUGIN_ROOT), [])

        # Explicit zero-self-leak check on this test file itself (strict T2 allowlist, zero exemption)
        self_src = (PLUGIN_ROOT / _SELF_REL).read_text(encoding="utf-8")
        self.assertEqual(
            scan_five_channels(
                self_src,
                idents=T1_IDENTS,
                ngrams=T1_NGRAMS,
                cjk=T1_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                mask_safetensors=False,
                check_substr=True,
                substr_by_len=T2_SUBSTR_BY_LEN,
                check_non_cpp=True,
                check_cas_default_doc=True,
            ),
            [],
            "test source itself must contain zero plaintext banned terms",
        )
        self_src_low = self_src.lower()
        for t3_sym in sorted(T3_ALLOW_UNDERSCORE_TOKENS - T2_ALLOW_UNDERSCORE_TOKENS):
            self.assertNotIn(t3_sym, self_src_low, "T3-only allowlist token leaked in plaintext")
        for key, val in _FX.items():
            if key in ("gh_pub_comfy", "gh_pub_sdk", "cjk_lora_ok"):
                continue
            items = val if isinstance(val, list) else [val]
            for h_item in items:
                decoded = _u(h_item)
                self.assertNotIn(decoded, self_src, f"canary {key} leaked in plaintext")

    # A16: Tier 1 negative controls (all dynamically decoded, zero plaintext)
    def test_tier1_rejects_personal_private_draft(self):
        bad_payloads = [
            _u(_FX["linux_home"]),
            _u(_FX["linux_media"]),
            _u(_FX["linux_mnt"]),
            _u(_FX["macos_users"]),
            _u(_FX["ctr_root"]),
            _u(_FX["win_fwd"]),
            _u(_FX["win_single"]),
            _u(_FX["win_double"]),
            _u(_FX["cpp_file"]),
            _u(_FX["go_file"]),
            _u(_FX["cu_file"]),
            _u(_FX["hpp_file"]),
            _u(_FX["draft"]),
            _u(_FX["gh_upper"]),
            _u(_FX["gh_ssh"]),
            _u(_FX["t1_machine"]),
            *(_u(x) for x in _FX["t1_codes"]),
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(idx=idx):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "sample.py").write_text(f"X = {payload!r}\n", encoding="utf-8")
                    self.assertNotEqual(check_tier1(root), [], f"Tier 1 missed payload #{idx}")

        # Single-line exemption on tests/text_encoding_test.py: ONLY _CONSOLE_PATH = is exempt
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tests").mkdir()
            win_dbl = _u(_FX["win_double"])
            (root / "tests" / "text_encoding_test.py").write_text(
                f'_CONSOLE_PATH = "{win_dbl}"\n', encoding="utf-8"
            )
            self.assertEqual(check_tier1(root), [])

            (root / "tests" / "text_encoding_test.py").write_text(
                f'_CONSOLE_PATH = "{win_dbl}"\n_OTHER_PATH = "{win_dbl}"\n',
                encoding="utf-8",
            )
            errs = check_tier1(root)
            self.assertTrue(any("text_encoding_test.py:2" in e for e in errs), errs)

        # Public GitHub URLs pass cleanly
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "links.md").write_text(
                f"{_u(_FX['gh_pub_comfy'])}\n{_u(_FX['gh_pub_sdk'])}\n",
                encoding="utf-8",
            )
            self.assertEqual(check_tier1(root), [])

    # A17: Tier 2 obfuscation, underscore tokens, channel-5 regex, ghost .py, marketing URLs, workflow desync
    def test_tier2_rejects_public_and_obfuscated_leaks(self):
        obfuscated = [
            _u(_FX["html_comment"]),
            _u(_FX["html_tag"]),
            _u(_FX["md_deco"]),
            _u(_FX["under_a"]),
            _u(_FX["under_b"]),
            *(_u(x) for x in _FX["t2_internal_unders"]),
            _u(_FX["cross_line_3g"]),
            _u(_FX["cjk_7"]),
            _u(_FX["cjk_5"]),
            _u(_FX["dot_a"]),
            _u(_FX["dot_b"]),
            _u(_FX["dot_c"]),
            _u(_FX["cas_doc_call"]),
            _u(_FX["cas_doc_cli"]),
        ]
        for idx, payload in enumerate(obfuscated):
            with self.subTest(obfuscated_idx=idx):
                with tempfile.TemporaryDirectory() as td:
                    root = _make_minimal_public_tree(Path(td))
                    with open(root / "README.md", "a", encoding="utf-8") as fh:
                        fh.write("\n" + payload + "\n")
                    self.assertNotEqual(check_tier2(root), [], f"Tier 2 missed obfuscated #{idx}")

        # docs/checkpoint-convert.md injections
        for key in ("fmt_a", "non_cpp", "cpp_conn", "zh_non_cpp", "zh_cpp_conn", "zh_tight_cpp_conn"):
            with self.subTest(ckpt_doc=key):
                with tempfile.TemporaryDirectory() as td:
                    root = _make_minimal_public_tree(Path(td))
                    with open(root / "docs" / "checkpoint-convert.md", "a", encoding="utf-8") as fh:
                        fh.write("\n" + _u(_FX[key]) + "\n")
                    self.assertNotEqual(check_tier2(root), [], f"Tier 2 missed checkpoint-convert {key}")

        # Nonexistent backticked .py ref in SECURITY.md
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            with open(root / "SECURITY.md", "a", encoding="utf-8") as fh:
                fh.write("\n" + _u(_FX["ghost_py"]) + "\n")
            errs = check_tier2(root)
            self.assertTrue(any("T2-missing-py-ref" in e for e in errs), errs)

        # Forbidden marketing URLs in README.md
        for key in ("pricing_url", "playground_url"):
            with tempfile.TemporaryDirectory() as td:
                root = _make_minimal_public_tree(Path(td))
                with open(root / "README.md", "a", encoding="utf-8") as fh:
                    fh.write("\n" + _u(_FX[key]) + "\n")
                errs = check_tier2(root)
                self.assertTrue(any("T2-forbidden-url" in e for e in errs), errs)

        # Workflow MarkdownNote single-field desync
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            wf = {
                "nodes": [
                    {
                        "id": 1,
                        "type": "MarkdownNote",
                        "widgets_values": ["Updated note."],
                        "widgets_values_named": {"text": "Stale note."},
                    }
                ]
            }
            (root / "example_workflows" / "demo.json").write_text(json.dumps(wf), encoding="utf-8")
            errs = check_tier2(root)
            self.assertTrue(any("T2-workflow-desync" in e for e in errs), errs)

        # Positive controls: allowed public APIs, Native C++/CUDA, Visual C++ Redistributable, LoRA CJK
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            safe_copy = (
                "apply_image_cas apply_sol_on_pipe cas_strength SolConfig\n"
                "Native C++/CUDA engine; Visual C++ Redistributable 2015-2022.\n"
                f"Standard {_u(_FX['cjk_lora_ok'])} LoRA adapter.\n"
            )
            with open(root / "README.md", "a", encoding="utf-8") as fh:
                fh.write("\n" + safe_copy)
            self.assertEqual(check_tier2(root), [])

    # A18: Tier 2 UI nested tooltip, OUTPUT_TOOLTIPS, and DESCRIPTION negative controls
    def test_tier2_rejects_nested_ui_tooltips_and_descriptions(self):
        canary = _u(_FX["ui_canary"])
        # 1. Nested tooltip inside __init__.py INPUT_TYPES
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            (root / "__init__.py").write_text(
                "class DemoNode:\n"
                "    @classmethod\n"
                "    def INPUT_TYPES(cls):\n"
                f"        return {{'required': {{'x': ('STRING', {{'tooltip': {canary!r}}})}}}}\n",
                encoding="utf-8",
            )
            errs = check_tier2(root)
            self.assertTrue(any("UI:__init__.py" in e for e in errs), errs)

        # 2. OUTPUT_TOOLTIPS inside __init__.py
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            (root / "__init__.py").write_text(
                f"class DemoNode:\n    OUTPUT_TOOLTIPS = ({canary!r},)\n",
                encoding="utf-8",
            )
            errs = check_tier2(root)
            self.assertTrue(any("UI:__init__.py" in e for e in errs), errs)

        # 3. DESCRIPTION inside qf_h3_vae.py
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            (root / "qf_h3_vae.py").write_text(
                f"class QuantFuncH3VAE:\n    DESCRIPTION = {canary!r}\n",
                encoding="utf-8",
            )
            errs = check_tier2(root)
            self.assertTrue(any("UI:qf_h3_vae.py" in e for e in errs), errs)

        # 4. web/quantfunc_auth_guidance.js OpSec & T2 leak detection
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            (root / "web").mkdir()
            (root / "web" / "quantfunc_auth_guidance.js").write_text(
                f"// {canary}\nconst s = 'x" + ".qf_" + "lic" + "ense" + "';\n",
                encoding="utf-8",
            )
            errs = check_tier2(root)
            self.assertTrue(any("T2-scan web/quantfunc_auth_guidance.js" in e for e in errs), errs)
            self.assertTrue(any("T2-auth-opsec web/quantfunc_auth_guidance.js" in e for e in errs), errs)

    def test_pub_docs_tier2_and_check_auth_opsec_cover_all_docs_and_region_refine(self):
        real_pub_docs = set(_pub_doc_paths(PLUGIN_ROOT))
        for expected in (
            "README.md",
            "README_zh.md",
            "CHANGELOG.md",
            "SECURITY.md",
            "THIRD_PARTY_NOTICES.md",
            "LICENSE",
            "docs/NETWORK.md",
            "docs/USER_GUIDE.md",
            "docs/RUNTIME_DEPS_INSTALL.md",
            "skills/quantfunc_install/SKILL.md",
            "skills/quantfunc_update/SKILL.md",
            "benchmarks/README.md",
        ):
            self.assertIn(expected, real_pub_docs)

        t2_canary = _u(_FX["under_a"])
        auth_canary = "x" + ".qf_" + "lic" + "ense"

        with tempfile.TemporaryDirectory() as td:
            clean_root = _make_minimal_public_tree(Path(td))
            (clean_root / "qf_region_refine.py").write_text("# clean region refine\n", encoding="utf-8")
            self.assertEqual(check_tier2(clean_root), [])
            self.assertEqual(check_auth_opsec(clean_root), [])

        for doc_rel in ("THIRD_PARTY_NOTICES.md", "benchmarks/README.md"):
            with self.subTest(t2_pub_doc=doc_rel):
                with tempfile.TemporaryDirectory() as td:
                    root = _make_minimal_public_tree(Path(td))
                    with open(root / doc_rel, "a", encoding="utf-8") as fh:
                        fh.write(f"\n{t2_canary}\n")
                    errs = check_tier2(root)
                    self.assertTrue(any(f"T2-scan {doc_rel}" in e for e in errs), errs)

        auth_targets = (
            "README.md",
            "README_zh.md",
            "CHANGELOG.md",
            "SECURITY.md",
            "LICENSE",
            "docs/NETWORK.md",
            "THIRD_PARTY_NOTICES.md",
            "benchmarks/README.md",
            "qf_region_refine.py",
        )
        for rel in auth_targets:
            with self.subTest(auth_opsec_target=rel):
                with tempfile.TemporaryDirectory() as td:
                    root = _make_minimal_public_tree(Path(td))
                    (root / "qf_region_refine.py").write_text("# clean\n", encoding="utf-8")
                    with open(root / rel, "a", encoding="utf-8") as fh:
                        fh.write(f"\n# {auth_canary}\n")
                    errs = check_auth_opsec(root)
                    self.assertIn(f"AuthOpSec:{rel}", errs, errs)

        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            sk = root / "skills" / "quantfunc_install" / "SKILL.md"
            sk.parent.mkdir(parents=True, exist_ok=True)
            sk.write_text("# clean skill\n", encoding="utf-8")
            self.assertIn("skills/quantfunc_install/SKILL.md", _pub_doc_paths(root))
            self.assertEqual(check_auth_opsec(root), [])
            sk.write_text("# leak " + "ed" + "25519\n", encoding="utf-8")
            self.assertIn("AuthOpSec:skills/quantfunc_install/SKILL.md", check_auth_opsec(root))

        # Regression guards for the strict 3-file runtime-deps packaging hash scope:
        # (i) Injecting the official runtime library token into docs/NETWORK.md MUST still be blocked by check_tier2;
        # (ii) Injecting any other Tier 2 banned canary into skills/quantfunc_install/SKILL.md MUST still be blocked.
        runtime_pkg_tok = _u("6375626c6173")
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            sk = root / "skills" / "quantfunc_install" / "SKILL.md"
            sk.parent.mkdir(parents=True, exist_ok=True)
            sk.write_text(f"# runtime deps\nUse {runtime_pkg_tok} wheel.\n", encoding="utf-8")
            self.assertEqual(check_tier2(root), [])

            with open(root / "docs" / "NETWORK.md", "a", encoding="utf-8") as fh:
                fh.write(f"\n{runtime_pkg_tok}\n")
            net_errs = check_tier2(root)
            self.assertTrue(any("T2-scan docs/NETWORK.md" in e for e in net_errs), net_errs)

        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            sk = root / "skills" / "quantfunc_install" / "SKILL.md"
            sk.parent.mkdir(parents=True, exist_ok=True)
            sk.write_text(f"# runtime deps\n{t2_canary}\n", encoding="utf-8")
            sk_errs = check_tier2(root)
            self.assertTrue(any("T2-scan skills/quantfunc_install/SKILL.md" in e for e in sk_errs), sk_errs)

    # A19: Narrow multi-suffix .safetensors mask positive & smuggle negative controls
    def test_multi_suffix_safetensors_mask_and_smuggle(self):
        allowed_filenames = (
            "ltx-2.5-22b-distilled-quantfunc-int4-r128-allin-int8.safetensors",
            "minimax_h3_fl2va_quantfunc_int4_r128-4step.safetensors",
            "minimax_h3_image_pruned_w4a8.safetensors",
            "moss_image_sft_W4A8.safetensors",
            "qwen3.5_9b_w4a8_gptq.safetensors",
        )
        for fname in allowed_filenames:
            with self.subTest(allowed=fname):
                hits = scan_five_channels(
                    f"Download `{fname}` from ModelScope.",
                    idents=T2_IDENTS,
                    ngrams=T2_NGRAMS,
                    cjk=T2_CJK,
                    allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                    mask_safetensors=True,
                    check_substr=True,
                    check_non_cpp=True,
                )
                self.assertEqual(hits, [], f"false positive on public filename {fname}: {hits}")

        smuggles = [
            *(_u(x) for x in _FX["asym_st"]),
            *(_u(x) for x in _FX["smug_shorts"]),
            *(_u(x) for x in _FX["smug_longs"]),
            _u(_FX["smug_phrase"]),
            _u(_FX["bare_r128"]),
            _u(_FX["bare_r32"]),
        ]
        for idx, bad in enumerate(smuggles):
            with self.subTest(smuggle_idx=idx):
                hits = scan_five_channels(
                    bad,
                    idents=T2_IDENTS,
                    ngrams=T2_NGRAMS,
                    cjk=T2_CJK,
                    allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                    mask_safetensors=True,
                    check_substr=True,
                    substr_by_len=T2_SUBSTR_BY_LEN,
                    check_non_cpp=True,
                )
                self.assertNotEqual(hits, [], f"smuggle #{idx} escaped Tier 2 mask")

    # A20: Tier 3 AST / tokenize / f-string / DataIntegrityError vs Class B compatibility
    def test_tier3_ast_fstring_vs_class_b(self):
        # Positive: Class B runtime symbols + workflow contract key -> 0 hits
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            arch_val = "".join(("v", "it", "3d"))
            sym_t6 = _u("5f656e67696e655f737570706f7274735f747261636b365f6176")
            sym_wrap = _u("4457445f4c4547414c5f4f555445525f5752415050455253")
            sym_ref = _u("6477645f706978656c5f726566696e6572") + "."
            sym_dim = _u("617564696f5f63726f73735f617474656e74696f6e5f64696d")
            sym_vae = _u("736f6c5f766165")
            (root / "class_b.py").write_text(
                "class Int8ConvRotLinear:\n"
                "    pass\n"
                f"{sym_t6} = True\n"
                f"{sym_wrap} = frozenset({{'', 'model.diffusion_model.'}})\n"
                f"def run(arch={arch_val!r}, cfg=None):\n"
                f"    prefix = {sym_ref!r}\n"
                f"    dim_key = {sym_dim!r}\n"
                "    if not cfg:\n"
                f"        raise ValueError('missing {sym_vae} entry')\n"
                "    return arch, prefix, dim_key\n",
                encoding="utf-8",
            )
            self.assertEqual(check_tier3(root), [])

        # Negative controls: docstring, comment, DataIntegrityError/UsageError/NotImplementedError, help=
        neg_snippets = [
            ("doc", f'"""{_u(_FX["t3_doc"])}."""\n'),
            ("cmt_fmt", f'# {_u(_FX["fmt_a"])}\n'),
            ("cmt_ua", f'# {_u(_FX["under_a"])}\n'),
            ("cmt_ub", f'# {_u(_FX["under_b"])}\n'),
            ("fstr_noncpp", f'def f(x):\n    raise DataIntegrityError(f"{_u(_FX["t3_noncpp_fstr"])}")\n'),
            ("fstr_ref", f'def f(pfx):\n    raise DataIntegrityError(f"{_u(_FX["t3_refiner_fstr"])}")\n'),
            ("unsup_pack", f'def f():\n    raise UnsupportedFormatError("{_u(_FX["t3_packed_err"])}")\n'),
            ("val_vae", f'def f():\n    raise ValueError("{_u(_FX["t3_vae_err"])}")\n'),
            ("usage_err", f'def f():\n    raise UsageError("{_u(_FX["t3_vae_err"])}")\n'),
            ("not_impl", f'def f():\n    raise NotImplementedError("{_u(_FX["t3_packed_err"])}")\n'),
            ("cli_help", f'def f(p):\n    p.add_argument("--s", help="{_u(_FX["t3_help"])}")\n'),
        ]
        for label, code in neg_snippets:
            with self.subTest(t3_neg=label):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "neg.py").write_text(code, encoding="utf-8")
                    self.assertNotEqual(check_tier3(root), [], f"Tier 3 missed {label}")

    # A21 (M-A4): Weakening each Tier 1/2/3 rule lets its matching negative control escape
    def test_mutation_weakened_rules_fail_controls(self):
        # 1. Weaken Windows path regex to single backslash only -> misses .py double backslash
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "p.py").write_text(f'P = "{_u(_FX["win_double"])}"\n', encoding="utf-8")
            self.assertNotEqual(check_tier1(root), [])
            weak_win_re = re.compile(r"[A-Za-z]:\\Us" + r"ers\\")
            self.assertEqual(check_tier1(root, personal_path_re=weak_win_re), [])

        # 2. Weaken text_encoding_test.py exemption to whole file -> misses non-L384 line
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tests").mkdir()
            wd = _u(_FX["win_double"])
            (root / "tests" / "text_encoding_test.py").write_text(
                f'_CONSOLE_PATH = "{wd}"\n_LEAK = "{wd}"\n', encoding="utf-8"
            )
            self.assertNotEqual(check_tier1(root), [])
            self.assertEqual(check_tier1(root, whole_file_exempt_text_encoding=True), [])

        # 3. Pollute T2_ALLOW_UNDERSCORE_TOKENS with T3 allowlist + internal tokens -> misses Tier 2 leak
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            leaked = [_u(x) for x in _FX["t2_internal_unders"]]
            with open(root / "README.md", "a", encoding="utf-8") as fh:
                fh.write("\n" + " ".join(leaked) + "\n")
            self.assertNotEqual(check_tier2(root), [])
            polluted = T3_ALLOW_UNDERSCORE_TOKENS | frozenset(leaked)
            self.assertEqual(check_tier2(root, t2_allow=polluted), [])

        # 4. Shrink substr_min_len 4 -> 6 -> misses 4/5-char smuggle filenames
        smug_short = _u(_FX["smug_shorts"][0])
        self.assertNotEqual(
            scan_five_channels(
                smug_short,
                idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS, mask_safetensors=True,
                substr_min_len=4,
            ),
            [],
        )
        self.assertEqual(
            scan_five_channels(
                smug_short,
                idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS, mask_safetensors=True,
                substr_min_len=6,
            ),
            [],
        )

        # 5. Disable underscore-split n-gram channel -> misses underscore phrase smuggle
        smug_ph = _u(_FX["smug_phrase"])
        self.assertNotEqual(
            scan_five_channels(
                smug_ph,
                idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS, mask_safetensors=True,
                enable_split_ngrams=True,
            ),
            [],
        )
        self.assertEqual(
            scan_five_channels(
                smug_ph,
                idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS, mask_safetensors=True,
                enable_split_ngrams=False,
            ),
            [],
        )

        # 6. Disable NON_CPP_RE -> misses channel-5 connector wording canaries (incl. tight CJK)
        nc_sample = (
            f"{_u(_FX['non_cpp'])} {_u(_FX['cpp_conn'])} "
            f"{_u(_FX['zh_non_cpp'])} {_u(_FX['zh_tight_cpp_conn'])}"
        )
        self.assertNotEqual(
            scan_five_channels(
                nc_sample, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, check_non_cpp=True
            ),
            [],
        )
        self.assertEqual(
            scan_five_channels(
                nc_sample, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, check_non_cpp=False
            ),
            [],
        )

        # 6b. Disable CAS_DEFAULT_DOC_RE -> misses default sharpening doc copy
        cas_sample = f"{_u(_FX['cas_doc_call'])} {_u(_FX['cas_doc_cli'])}"
        self.assertNotEqual(
            scan_five_channels(
                cas_sample,
                idents=T2_IDENTS,
                ngrams=T2_NGRAMS,
                cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                check_cas_default_doc=True,
            ),
            [],
        )
        self.assertEqual(
            scan_five_channels(
                cas_sample,
                idents=T2_IDENTS,
                ngrams=T2_NGRAMS,
                cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                check_cas_default_doc=False,
            ),
            [],
        )

        # 6c. Shrink substr_max_len 24 -> 12 -> misses 17-char smuggle filename
        smug_17 = _u(_FX["smug_longs"][-1])
        self.assertNotEqual(
            scan_five_channels(
                smug_17,
                idents=T2_IDENTS,
                ngrams=T2_NGRAMS,
                cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                mask_safetensors=True,
                substr_by_len=T2_SUBSTR_BY_LEN,
                substr_max_len=24,
            ),
            [],
        )
        self.assertEqual(
            scan_five_channels(
                smug_17,
                idents=T2_IDENTS,
                ngrams=T2_NGRAMS,
                cjk=T2_CJK,
                allow_underscore=T2_ALLOW_UNDERSCORE_TOKENS,
                mask_safetensors=True,
                substr_by_len=T2_SUBSTR_BY_LEN,
                substr_max_len=12,
            ),
            [],
        )

        # 7. Drop DataIntegrityError from ast.Raise -> misses f-string DataIntegrityError leak
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "m.py").write_text(
                f'def f(x):\n    raise DataIntegrityError(f"{_u(_FX["t3_noncpp_fstr"])}")\n',
                encoding="utf-8",
            )
            self.assertNotEqual(check_tier3(root), [])
            self.assertEqual(
                check_tier3(root, raise_exc_names=DEFAULT_RAISE_EXC_NAMES - {"DataIntegrityError"}),
                [],
            )

        # 8. Disable HTML stripping -> misses HTML comment/tag split bypass
        hc = _u(_FX["html_comment"])
        self.assertNotEqual(
            scan_five_channels(hc, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, strip_html=True),
            [],
        )
        self.assertEqual(
            scan_five_channels(hc, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, strip_html=False),
            [],
        )

        # 9. Shrink CJK window 8 -> 4 -> misses 7-char and 5-char CJK phrases
        for key in ("cjk_7", "cjk_5"):
            txt = _u(_FX[key])
            self.assertNotEqual(
                scan_five_channels(txt, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, cjk_max_len=8),
                [],
            )
            self.assertEqual(
                scan_five_channels(txt, idents=T2_IDENTS, ngrams=T2_NGRAMS, cjk=T2_CJK, cjk_max_len=4),
                [],
            )

        # 10. Disable ast.JoinedStr f-string extraction -> misses f-string raise leak
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "m.py").write_text(
                f'def f(pfx):\n    raise DataIntegrityError(f"{_u(_FX["t3_refiner_fstr"])}")\n',
                encoding="utf-8",
            )
            self.assertNotEqual(check_tier3(root, extract_fstrings=True), [])
            self.assertEqual(check_tier3(root, extract_fstrings=False), [])

        # 11. Skip nested tooltip extraction -> misses __init__.py nested tooltip canary
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            canary = _u(_FX["ui_canary"])
            (root / "__init__.py").write_text(
                "class DemoNode:\n"
                "    @classmethod\n"
                "    def INPUT_TYPES(cls):\n"
                f"        return {{'required': {{'x': ('STRING', {{'tooltip': {canary!r}}})}}}}\n",
                encoding="utf-8",
            )
            self.assertNotEqual(check_tier2(root, extract_nested_tooltips=True), [])
            self.assertEqual(check_tier2(root, extract_nested_tooltips=False), [])

        # 12. Skip docs/checkpoint-convert.md -> misses leak injected into that doc
        with tempfile.TemporaryDirectory() as td:
            root = _make_minimal_public_tree(Path(td))
            with open(root / "docs" / "checkpoint-convert.md", "a", encoding="utf-8") as fh:
                fh.write("\n" + _u(_FX["fmt_a"]) + "\n")
            self.assertNotEqual(check_tier2(root), [])
            self.assertEqual(
                check_tier2(root, skip_docs=frozenset({"docs/checkpoint-convert.md"})),
                [],
            )

    # A22: ltx_connectors_provenance_verify shallow-clone safety + synthetic pass/fail/skip
    def test_ltx_provenance_verify_shallow_and_synthetic(self):
        vpath = PLUGIN_ROOT / "tests" / "ltx_connectors_provenance_verify.py"
        spec = importlib.util.spec_from_file_location("ltx_prov_under_test", vpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # 1. Shallow clone paths with COMFY_ROOT unset -> no IndexError, returns "", main([]) -> 77
        saved_cr = os.environ.pop("COMFY_ROOT", None)
        try:
            self.assertEqual(mod._default_comfy_root("/ComfyUI-QuantFunc/tests/ltx_connectors_provenance_verify.py"), "")
            self.assertEqual(mod._default_comfy_root("/x.py"), "")
            saved_fn = mod._default_comfy_root
            mod._default_comfy_root = lambda script_path=None: ""
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_skip = mod.main([])
                self.assertEqual(rc_skip, 77)
                self.assertIn("SKIP:", buf.getvalue())
            finally:
                mod._default_comfy_root = saved_fn
        finally:
            if saved_cr is not None:
                os.environ["COMFY_ROOT"] = saved_cr

        # 2. Synthetic 3 matching safetensors -> rc=0 & VERDICT: PASS; 1-byte tamper -> rc=1 & VERDICT: FAIL
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            vid_k = "model.diffusion_model.video_embeddings_connector.0.weight"
            aud_k = "model.diffusion_model.audio_embeddings_connector.0.weight"
            comp_p = base / "completion.safetensors"
            mir_p = base / "mirror.safetensors"
            all_p = base / "allin.safetensors"
            payload = {vid_k: b"\x01\x02\x03\x04", aud_k: b"\x05\x06\x07\x08"}
            _write_safetensors(comp_p, payload)
            _write_safetensors(mir_p, {**payload, "other.weight": b"\x99\x99"})
            _write_safetensors(all_p, {**payload, "dit.weight": b"\xaa\xbb"})

            buf_pass = io.StringIO()
            with contextlib.redirect_stdout(buf_pass):
                rc_pass = mod.main(["--completion", str(comp_p), "--mirror", str(mir_p), "--allin", str(all_p)])
            self.assertEqual(rc_pass, 0, buf_pass.getvalue())
            self.assertIn("VERDICT: PASS", buf_pass.getvalue())

            # Tamper 1 byte in mirror connector tensor
            _write_safetensors(mir_p, {vid_k: b"\x01\x02\x03\xFF", aud_k: b"\x05\x06\x07\x08"})
            buf_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_fail):
                rc_fail = mod.main(["--completion", str(comp_p), "--mirror", str(mir_p), "--allin", str(all_p)])
            self.assertEqual(rc_fail, 1, buf_fail.getvalue())
            self.assertIn("VERDICT: FAIL", buf_fail.getvalue())


if __name__ == "__main__":
    unittest.main()
