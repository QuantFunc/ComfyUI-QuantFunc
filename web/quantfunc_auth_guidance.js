import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const API_KEY_ROUTE = "/quantfunc/api_key";
const MODAL_ROLE = "auth-guidance-modal";
const DEDUP_WINDOW_MS = 1500;
const GUIDANCE_URL_MAX_LEN = 256;
const ALLOWED_GUIDANCE_HOSTS = new Set(["www.quantfunc.com", "quantfunc.com"]);
const GUIDANCE_URL_SUFFIX_RE = /^\/[A-Za-z0-9._~/?#=&-]*$/;
const GUIDANCE_PREFIX_RE =
  /^\[QF_GUIDANCE:([A-Z0-9_]{1,64})\]\s*(.*?)\s*\(pricing:\s*(\S+)\s*\|\s*account:\s*(\S+)\)\s*$/;
const ANSI_ESCAPE_RE = /\x1b\[[0-9;?]*[A-Za-z]/g;
const CTRL_CHARS_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
const API_KEY_ANY_RE = /qf_[0-9a-fA-F]{8,}/g;
const DEVICE_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

const DEFAULT_UPGRADE_URL = "https://www.quantfunc.com/#pricing";
const DEFAULT_ACCOUNT_URL = "https://www.quantfunc.com/account";
const DEFAULT_INSTALL_URL = "https://www.quantfunc.com/install";
const DEFAULT_BILLING_URL = "https://www.quantfunc.com/account?tab=billing";

const CODE_META = {
  TRIAL_EXPIRED_SUBSCRIBE_REQUIRED: {
    requiresApiKey: true,
    action: "subscribe_and_set_api_key",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc 7-Day Trial Ended",
      summary:
        "Your 7-day GPU trial for commercial acceleration / multi-GPU features has ended. Single-GPU open/free models remain free. Subscribe on QuantFunc and paste your API key below to continue.",
      upgradeLabel: "View Plans & Subscribe",
      accountLabel: "Manage Account & Keys",
    },
    zh: {
      title: "QuantFunc 7 天免费试用已结束",
      summary:
        "本机商用加速 / 多卡并行的 7 天试用已结束（单卡免费与非商用模型仍可永久免费使用）。请订阅套餐并在下方保存您的 API Key 以继续使用。",
      upgradeLabel: "查看套餐并订阅",
      accountLabel: "前往账户获取 Key",
    },
  },
  API_KEY_REQUIRED: {
    requiresApiKey: true,
    action: "set_api_key",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc API Key Required",
      summary:
        "An active QuantFunc API key is required for this resource or offline multi-GPU activation. Enter your personal API key (qf_...) below or inspect your account.",
      upgradeLabel: "View Plans",
      accountLabel: "Open Account & API Keys",
    },
    zh: {
      title: "需要 QuantFunc API Key",
      summary:
        "当前资源或授权模式需要有效的个人 QuantFunc API Key。请在下方输入并保存您的 API Key（qf_...），或前往账户页面查看。",
      upgradeLabel: "查看套餐",
      accountLabel: "账户与 API Key",
    },
  },
  INVALID_API_KEY: {
    requiresApiKey: true,
    action: "check_api_key",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Invalid or Revoked API Key",
      summary:
        "The configured QuantFunc API key was rejected or has been revoked. Please check your key in your QuantFunc account and enter a valid API key below.",
      upgradeLabel: "View Plans",
      accountLabel: "Check API Key in Account",
    },
    zh: {
      title: "API Key 无效或已失效",
      summary:
        "当前配置的 QuantFunc API Key 无效或已被停用。请前往账户核对有效密钥，并在下方重新保存。",
      upgradeLabel: "查看套餐",
      accountLabel: "前往账户核对 Key",
    },
  },
  SUBSCRIPTION_REQUIRED: {
    requiresApiKey: false,
    action: "subscribe",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc Subscription Required",
      summary:
        "Your 7-day trial has ended and your API key does not currently have an active PC Engine subscription. Single-GPU free models remain free. Subscribe to unlock unlimited commercial 4-bit & multi-GPU runs.",
      upgradeLabel: "Subscribe Now",
      accountLabel: "Manage Account",
    },
    zh: {
      title: "需要有效 QuantFunc 订阅",
      summary:
        "本机 7 天试用已结束，当前账号尚未开通有效的 PC Engine 订阅（单卡免费模型不受影响）。订阅后即可无限畅用商用 4-bit 与多卡并行加速。",
      upgradeLabel: "立即订阅套餐",
      accountLabel: "管理我的账户",
    },
  },
  SUBSCRIPTION_PAST_DUE: {
    requiresApiKey: false,
    action: "update_payment_method",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_BILLING_URL,
    en: {
      title: "QuantFunc Subscription Payment Past Due",
      summary:
        "Your QuantFunc subscription renewal is past due. Please update your payment method in Billing Settings to restore commercial & multi-GPU access.",
      upgradeLabel: "View Plans",
      accountLabel: "Update Payment Method",
    },
    zh: {
      title: "QuantFunc 订阅扣款逾期",
      summary:
        "您的 QuantFunc 订阅续费扣款逾期。请前往账单页面更新支付方式，恢复后即可立即继续使用。",
      upgradeLabel: "查看套餐",
      accountLabel: "更新支付方式",
    },
  },
  MACHINE_LIMIT_REACHED: {
    requiresApiKey: false,
    action: "unbind_or_upgrade",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc Seat Quota Reached",
      summary:
        "All weighted GPU seats in your current plan's seat quota are in use. Seats follow your QuantFunc account. Release an unused machine in your account portal or upgrade your plan tier.",
      upgradeLabel: "Upgrade Plan Tier",
      accountLabel: "Manage Seat Quota",
    },
    zh: {
      title: "已达订阅授权席位上限",
      summary:
        "当前套餐下的可用授权席位已满（按加权 GPU 席位与 QuantFunc 账号绑定）。请前往账户页面释放闲置席位，或升级至更大授权席位的订阅套餐。",
      upgradeLabel: "升级订阅套餐",
      accountLabel: "前往管理席位",
    },
  },
  UPGRADE_REQUIRED: {
    requiresApiKey: false,
    action: "upgrade_client",
    upgradeUrl: DEFAULT_INSTALL_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc Client Update Required",
      summary:
        "This model or server policy requires a newer QuantFunc plugin/engine version. Run `python update.py` inside ComfyUI-QuantFunc or visit the install page.",
      upgradeLabel: "Download Latest Update",
      accountLabel: "Account Portal",
    },
    zh: {
      title: "需要更新 QuantFunc 插件与引擎",
      summary:
        "当前模型或服务端要求更新版本的 QuantFunc 插件与引擎。请在插件目录运行 `python update.py`，或访问安装页获取最新版本。",
      upgradeLabel: "获取最新版本",
      accountLabel: "前往账户中心",
    },
  },
  PRO_CARD_NOT_ALLOWED: {
    requiresApiKey: false,
    action: "upgrade",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Workstation / Pro GPU Requires Studio or Team",
      summary:
        "A professional workstation GPU (such as RTX PRO, Ada Generation, L40S/L20/L4, or A10/A40) was detected on this machine. Personal plans cover GeForce RTX & Tesla T4; upgrade to Studio or Team to run on workstation GPUs.",
      upgradeLabel: "Upgrade to Studio / Team",
      accountLabel: "Manage Account",
    },
    zh: {
      title: "专业卡 / 工作站卡需要 Studio 或 Team 订阅",
      summary:
        "检测到本机配备专业工作站显卡（如 RTX PRO / Ada Generation / L40S / L20 / L4 / A10 / A40）。个人版仅支持 GeForce RTX 消费卡与 Tesla T4，升级至工作室版或团队版即可立即使用。",
      upgradeLabel: "升级至工作室 / 团队版",
      accountLabel: "管理我的账户",
    },
  },
  GPU_COUNT_LIMIT_EXCEEDED: {
    requiresApiKey: false,
    action: "upgrade",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Per-Machine GPU Limit Exceeded",
      summary:
        "This machine has more GPUs than allowed by your current plan tier (Personal <=2, Studio <=4, Team <=8 GPUs per machine). Upgrade your plan tier to run on this host.",
      upgradeLabel: "Upgrade Plan Tier",
      accountLabel: "Manage Account",
    },
    zh: {
      title: "超出当前套餐单机 GPU 数量上限",
      summary:
        "本机显卡数量超出当前订阅档位的单机上限（个人版 <=2 卡、工作室版 <=4 卡、团队版 <=8 卡）。请升级订阅档位以在此主机上运行。",
      upgradeLabel: "升级订阅套餐",
      accountLabel: "管理我的账户",
    },
  },
  BINDING_OFFLINE_LOCKED: {
    requiresApiKey: false,
    action: "manage_devices",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Seat Binding Locked for Offline Window",
      summary:
        "This authorization seat is currently locked for an active offline license window. Manage your seat quota or view lock status in your QuantFunc account portal.",
      upgradeLabel: "View Plans",
      accountLabel: "Manage Seats",
    },
    zh: {
      title: "该授权席位处于离线锁定期",
      summary:
        "当前授权席位处于离线授权锁定期内，锁定期满前不可变更或释放。请前往账户中心查看席位锁定状态。",
      upgradeLabel: "查看套餐",
      accountLabel: "管理授权席位",
    },
  },
  K_SM120_USE_NVFP4: {
    requiresApiKey: false,
    action: "use_nvfp4",
    upgradeUrl: DEFAULT_INSTALL_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Use NVFP4 Weights on RTX 50 / RTX PRO 6000 (SM120)",
      summary:
        "RTX 50 series and RTX PRO 6000 (Blackwell SM120) require *_nvfp4.safetensors weights for this model instead of INT4 weights. Download the *_nvfp4.safetensors checkpoint from QuantFunc and reload.",
      upgradeLabel: "Download NVFP4 Weights",
      accountLabel: "Manage Account",
    },
    zh: {
      title: "RTX 50 / RTX PRO 6000 (SM120) 请使用 NVFP4 权重",
      summary:
        "检测到本机为 RTX 50 系列或 RTX PRO 6000（Blackwell SM120）显卡，该模型请使用 *_nvfp4.safetensors 权重文件替代 INT4 权重后重新加载。",
      upgradeLabel: "查看 NVFP4 权重下载",
      accountLabel: "管理我的账户",
    },
  },
};

export function isAllowedGuidanceUrl(url) {
  if (typeof url !== "string" || url.length < 1 || url.length > GUIDANCE_URL_MAX_LEN) {
    return false;
  }
  if (!url.startsWith("https://")) {
    return false;
  }
  const rest = url.slice("https://".length);
  let cut = rest.length;
  for (const sep of ["/", "?", "#"]) {
    const idx = rest.indexOf(sep);
    if (idx !== -1 && idx < cut) {
      cut = idx;
    }
  }
  const authority = rest.slice(0, cut);
  const suffix = rest.slice(cut);
  if (!ALLOWED_GUIDANCE_HOSTS.has(authority)) {
    return false;
  }
  if (suffix.length > 0) {
    if (!GUIDANCE_URL_SUFFIX_RE.test(suffix)) {
      return false;
    }
    const qFirst = suffix.indexOf("?");
    const qLast = suffix.lastIndexOf("?");
    if (qFirst !== qLast) {
      return false;
    }
    const hFirst = suffix.indexOf("#");
    const hLast = suffix.lastIndexOf("#");
    if (hFirst !== hLast) {
      return false;
    }
    if (qFirst !== -1 && hFirst !== -1 && qFirst > hFirst) {
      return false;
    }
    const pathOnly = suffix.split("#", 1)[0].split("?", 1)[0];
    if (pathOnly.split("/").includes("..")) {
      return false;
    }
  }
  return true;
}

export function sanitizeGuidanceUrl(url, fallback = DEFAULT_ACCOUNT_URL) {
  if (isAllowedGuidanceUrl(url)) {
    return url;
  }
  return isAllowedGuidanceUrl(fallback) ? fallback : DEFAULT_ACCOUNT_URL;
}

export function redactApiKeys(text) {
  if (text === null || text === undefined) {
    return "";
  }
  return String(text)
    .replace(ANSI_ESCAPE_RE, "")
    .replace(CTRL_CHARS_RE, " ")
    .replace(/[\r\n\t]+/g, " ")
    .replace(API_KEY_ANY_RE, "qf_***");
}

export function sanitizeDeviceId(value) {
  const s = typeof value === "string" ? value.trim().toLowerCase() : "";
  return DEVICE_ID_RE.test(s) ? s : "";
}

function sanitizeAction(action) {
  const s = typeof action === "string" ? action.trim().toLowerCase() : "";
  return /^[a-z0-9_-]{1,64}$/.test(s) ? s : "";
}

export function parseAuthGuidance(detail) {
  const raw = String(detail ?? "").replace(/\s+$/, "");
  const m = GUIDANCE_PREFIX_RE.exec(raw);
  if (!m) {
    return null;
  }
  const errorCode = m[1];
  const meta = CODE_META[errorCode];
  const cleanedMsg = redactApiKeys(m[2])
    .replace(/\[QF_GUIDANCE:[^\]]*\]/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();
  const out = {
    error_code: errorCode,
    known_code: Boolean(meta),
    requires_api_key: meta ? meta.requiresApiKey : false,
    action: meta ? meta.action : "",
    message: cleanedMsg,
    upgrade_url: sanitizeGuidanceUrl(m[3], meta ? meta.upgradeUrl : DEFAULT_UPGRADE_URL),
    account_url: sanitizeGuidanceUrl(m[4], meta ? meta.accountUrl : DEFAULT_ACCOUNT_URL),
  };
  const usedMatch = /"?slots_used"?\s*[:=]\s*(\d+)/.exec(cleanedMsg);
  const limitMatch = /"?slots_limit"?\s*[:=]\s*(\d+)/.exec(cleanedMsg);
  if (usedMatch && limitMatch) {
    out.slots_used = Number(usedMatch[1]);
    out.slots_limit = Number(limitMatch[1]);
  } else {
    const pairMatch = /\b(\d+)\/(\d+)\s+(?:seats?|devices?)\b/.exec(cleanedMsg);
    if (pairMatch) {
      out.slots_used = Number(pairMatch[1]);
      out.slots_limit = Number(pairMatch[2]);
    }
  }
  return out;
}

function normalizeGuidancePayload(rawPayload) {
  if (!rawPayload || typeof rawPayload !== "object") {
    return null;
  }
  const codeRaw = String(rawPayload.error_code ?? "").trim();
  if (!/^[A-Z0-9_]{1,64}$/.test(codeRaw)) {
    return null;
  }
  const meta = CODE_META[codeRaw];
  const requiresApiKey =
    typeof rawPayload.requires_api_key === "boolean"
      ? rawPayload.requires_api_key
      : meta
        ? meta.requiresApiKey
        : false;
  return {
    error_code: codeRaw,
    known_code: Boolean(meta),
    requires_api_key: requiresApiKey,
    action: sanitizeAction(rawPayload.action) || (meta ? meta.action : ""),
    message: redactApiKeys(rawPayload.user_message ?? rawPayload.message ?? "").trim(),
    upgrade_url: sanitizeGuidanceUrl(rawPayload.upgrade_url, meta ? meta.upgradeUrl : DEFAULT_UPGRADE_URL),
    account_url: sanitizeGuidanceUrl(rawPayload.account_url, meta ? meta.accountUrl : DEFAULT_ACCOUNT_URL),
    slots_used:
      rawPayload.slots_used !== undefined &&
      rawPayload.slots_used !== null &&
      Number.isFinite(Number(rawPayload.slots_used))
        ? Number(rawPayload.slots_used)
        : undefined,
    slots_limit:
      rawPayload.slots_limit !== undefined &&
      rawPayload.slots_limit !== null &&
      Number.isFinite(Number(rawPayload.slots_limit))
        ? Number(rawPayload.slots_limit)
        : undefined,
    trial_ended_at:
      typeof rawPayload.trial_ended_at === "string" ? redactApiKeys(rawPayload.trial_ended_at).trim() : "",
    device_id: sanitizeDeviceId(rawPayload.device_id),
    lang: rawPayload.lang === "zh" || rawPayload.lang === "en" ? rawPayload.lang : undefined,
  };
}

function detectLang(payload) {
  if (payload?.lang === "zh" || payload?.lang === "en") {
    return payload.lang;
  }
  if (typeof navigator !== "undefined") {
    const prefs = [navigator.language, ...(Array.isArray(navigator.languages) ? navigator.languages : [])];
    for (const entry of prefs) {
      if (typeof entry === "string" && entry.trim()) {
        return /^zh\b/i.test(entry.trim()) ? "zh" : "en";
      }
    }
  }
  return "en";
}

function unknownCopy(lang) {
  if (lang === "zh") {
    return {
      title: "QuantFunc 授权提示",
      summary: "当前操作需要检查您的 QuantFunc 订阅或授权状态，请查看下方提示信息或前往账户确认。",
      upgradeLabel: "查看套餐",
      accountLabel: "管理我的账户",
    };
  }
  return {
    title: "QuantFunc Authorization Notice",
    summary: "Please review the authorization details below or check your QuantFunc account status.",
    upgradeLabel: "View Plans",
    accountLabel: "Manage Account",
  };
}

let activeModalEl = null;
let escapeHandler = null;
let lastEventKey = "";
let lastEventAt = 0;

export function closeActiveModal(resetDedup = false) {
  if (escapeHandler && typeof document !== "undefined" && typeof document.removeEventListener === "function") {
    document.removeEventListener("keydown", escapeHandler);
  }
  escapeHandler = null;
  if (activeModalEl && typeof activeModalEl.remove === "function") {
    activeModalEl.remove();
  }
  activeModalEl = null;
  if (typeof document !== "undefined" && typeof document.querySelectorAll === "function") {
    for (const stale of document.querySelectorAll(`[data-qf-role="${MODAL_ROLE}"]`)) {
      stale.remove?.();
    }
  }
  if (resetDedup) {
    lastEventKey = "";
    lastEventAt = 0;
  }
}

function makeTextEl(tag, text, role = null, styleText = "") {
  const el = document.createElement(tag);
  if (role) {
    el.setAttribute("data-qf-role", role);
  }
  if (styleText) {
    el.setAttribute("style", styleText);
  }
  if (text !== undefined && text !== null) {
    el.textContent = String(text);
  }
  return el;
}

function makeLinkEl(href, text, role, styleText) {
  const link = document.createElement("a");
  link.setAttribute("data-qf-role", role);
  link.setAttribute("style", styleText);
  link.href = sanitizeGuidanceUrl(href);
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = String(text);
  return link;
}

function renderAuthGuidanceModal(rawPayload) {
  if (typeof document === "undefined" || !document.body) {
    return false;
  }
  const payload = normalizeGuidancePayload(rawPayload);
  if (!payload) {
    return false;
  }

  closeActiveModal();

  let lang = detectLang(payload);
  const meta = CODE_META[payload.error_code];

  const overlay = document.createElement("div");
  overlay.id = "qf-auth-guidance-modal";
  overlay.setAttribute("data-qf-role", MODAL_ROLE);
  overlay.setAttribute("data-qf-code", payload.error_code);
  overlay.setAttribute(
    "style",
    "position:fixed;inset:0;z-index:99999;background:rgba(10,12,18,0.72);display:flex;" +
      "align-items:center;justify-content:center;padding:20px;font-family:system-ui,-apple-system,sans-serif;",
  );

  const card = document.createElement("div");
  card.setAttribute("data-qf-role", "auth-guidance-card");
  card.setAttribute(
    "style",
    "width:min(520px,100%);background:#171a21;color:#eef2f7;border:1px solid #2e3646;" +
      "border-radius:12px;padding:20px 22px;box-shadow:0 20px 48px rgba(0,0,0,0.55);",
  );

  const headerRow = document.createElement("div");
  headerRow.setAttribute(
    "style",
    "display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:10px;",
  );

  const titleEl = makeTextEl("h3", "", "title", "margin:0;font-size:17px;font-weight:600;color:#ffffff;");
  const headerControls = document.createElement("div");
  headerControls.setAttribute("style", "display:flex;gap:8px;align-items:center;");

  const langBtn = makeTextEl(
    "button",
    "",
    "lang-toggle",
    "background:#232936;color:#cbd5e1;border:1px solid #364154;border-radius:6px;" +
      "padding:4px 9px;font-size:12px;cursor:pointer;",
  );
  langBtn.type = "button";

  const closeBtn = makeTextEl(
    "button",
    "×",
    "close-btn",
    "background:transparent;color:#94a3b8;border:none;font-size:20px;line-height:1;cursor:pointer;padding:2px 6px;",
  );
  closeBtn.type = "button";
  closeBtn.addEventListener("click", () => closeActiveModal(true));

  headerControls.appendChild(langBtn);
  headerControls.appendChild(closeBtn);
  headerRow.appendChild(titleEl);
  headerRow.appendChild(headerControls);

  const codeBadge = makeTextEl(
    "div",
    payload.error_code,
    "code",
    "display:inline-block;font-family:monospace;font-size:11px;padding:2px 7px;border-radius:4px;" +
      "background:#242b38;color:#93c5fd;margin-bottom:10px;",
  );

  const summaryEl = makeTextEl(
    "p",
    "",
    "summary",
    "margin:0 0 10px 0;font-size:13.5px;line-height:1.55;color:#dbe2ea;",
  );

  const quotaEl = makeTextEl(
    "div",
    "",
    "quota",
    "margin:0 0 10px 0;font-size:13px;color:#fcd34d;display:none;",
  );

  let currentDeviceId = payload.device_id || "";
  let deviceIdCopied = false;
  const deviceIdRow = document.createElement("div");
  deviceIdRow.setAttribute("data-qf-role", "device-id-row");
  deviceIdRow.setAttribute(
    "style",
    currentDeviceId
      ? "margin:0 0 12px 0;padding:8px 10px;border-radius:8px;background:#121620;border:1px solid #262d3b;" +
          "display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:12px;color:#cbd5e1;"
      : "display:none;",
  );
  const deviceIdLabel = makeTextEl("span", "", "device-id-label", "font-weight:600;color:#94a3b8;");
  const deviceIdCode = makeTextEl(
    "code",
    currentDeviceId,
    "device-id",
    "font-family:monospace;font-size:12px;color:#e2e8f0;background:#0d1017;padding:2px 6px;" +
      "border-radius:4px;word-break:break-all;",
  );
  const deviceIdCopyBtn = makeTextEl(
    "button",
    "",
    "device-id-copy",
    "background:#232936;color:#cbd5e1;border:1px solid #364154;border-radius:5px;" +
      "padding:2px 8px;font-size:11.5px;cursor:pointer;",
  );
  deviceIdCopyBtn.type = "button";
  const deviceIdHint = makeTextEl(
    "div",
    "",
    "device-id-hint",
    "flex-basis:100%;font-size:11.5px;color:#94a3b8;",
  );
  deviceIdRow.appendChild(deviceIdLabel);
  deviceIdRow.appendChild(deviceIdCode);
  deviceIdRow.appendChild(deviceIdCopyBtn);
  deviceIdRow.appendChild(deviceIdHint);

  const detailEl = makeTextEl(
    "div",
    payload.message,
    "message",
    "margin:0 0 14px 0;padding:10px 12px;border-radius:8px;background:#11141a;border:1px solid #262d3b;" +
      "font-size:12.5px;line-height:1.45;color:#cbd5e1;word-break:break-word;",
  );
  if (!payload.message) {
    detailEl.setAttribute("style", "display:none;");
  }

  let keyInput = null;
  let saveBtn = null;
  let statusEl = null;
  let formBox = null;

  if (payload.requires_api_key) {
    formBox = document.createElement("div");
    formBox.setAttribute("data-qf-role", "api-key-section");
    formBox.setAttribute(
      "style",
      "margin:0 0 14px 0;padding:12px;border-radius:8px;background:#121620;border:1px solid #2a3345;",
    );

    const inputRow = document.createElement("div");
    inputRow.setAttribute("style", "display:flex;gap:8px;align-items:center;");

    keyInput = document.createElement("input");
    keyInput.type = "password";
    keyInput.autocomplete = "off";
    keyInput.setAttribute("data-qf-role", "api-key-input");
    keyInput.setAttribute(
      "style",
      "flex:1;min-width:0;padding:8px 10px;border-radius:6px;border:1px solid #39445a;" +
        "background:#0d1017;color:#f8fafc;font-size:13px;",
    );

    saveBtn = makeTextEl(
      "button",
      "",
      "api-key-save",
      "padding:8px 14px;border-radius:6px;border:none;background:#3b82f6;color:#ffffff;" +
        "font-size:13px;font-weight:600;cursor:pointer;white-space:nowrap;",
    );
    saveBtn.type = "button";

    statusEl = makeTextEl(
      "div",
      "",
      "api-key-status",
      "margin-top:8px;font-size:12px;color:#f87171;min-height:16px;",
    );

    inputRow.appendChild(keyInput);
    inputRow.appendChild(saveBtn);
    formBox.appendChild(inputRow);
    formBox.appendChild(statusEl);

    saveBtn.addEventListener("click", async () => {
      const candidate = String(keyInput.value ?? "").trim();
      if (!candidate) {
        statusEl.textContent =
          lang === "zh" ? "请输入有效的 API Key（qf_...）。" : "Please enter a valid API key (qf_...).";
        return;
      }
      saveBtn.disabled = true;
      statusEl.textContent = lang === "zh" ? "正在保存..." : "Saving...";
      try {
        const res = await api.fetchApi(API_KEY_ROUTE, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ key: candidate }),
        });
        let answer = {};
        try {
          answer = await res.json();
        } catch {
          answer = {};
        }
        if (res.ok && answer?.saved === true) {
          keyInput.value = "";
          lastEventKey = "";
          lastEventAt = 0;
          if (typeof window !== "undefined" && typeof window.dispatchEvent === "function") {
            const evPayload = { detail: { shown: answer.shown ?? "" } };
            const ev =
              typeof CustomEvent === "function"
                ? new CustomEvent("quantfunc:api_key_updated", evPayload)
                : Object.assign(new Event("quantfunc:api_key_updated"), evPayload);
            window.dispatchEvent(ev);
          }
          closeActiveModal(true);
          return;
        }
        statusEl.textContent =
          lang === "zh"
            ? "API Key 未能保存，请检查格式（qf_ 后接 64 位十六进制字符）并重试。"
            : "Could not save API key. Check the key format (qf_ followed by 64 hex chars) and try again.";
      } catch {
        statusEl.textContent =
          lang === "zh"
            ? "保存 API Key 请求失败，请确认 ComfyUI 服务运行正常后重试。"
            : "Failed to contact ComfyUI to save API key. Please try again.";
      } finally {
        saveBtn.disabled = false;
      }
    });
  }

  const actionsRow = document.createElement("div");
  actionsRow.setAttribute("style", "display:flex;flex-wrap:wrap;gap:10px;justify-content:flex-end;");

  const accountLink = makeLinkEl(
    payload.account_url,
    "",
    "account-link",
    "padding:8px 14px;border-radius:6px;background:#232a38;color:#e2e8f0;text-decoration:none;font-size:13px;",
  );
  const upgradeLink = makeLinkEl(
    payload.upgrade_url,
    "",
    "upgrade-link",
    "padding:8px 14px;border-radius:6px;background:#10b981;color:#06231a;font-weight:600;" +
      "text-decoration:none;font-size:13px;",
  );

  actionsRow.appendChild(accountLink);
  actionsRow.appendChild(upgradeLink);

  const applyCopy = () => {
    const copy = meta ? meta[lang] : unknownCopy(lang);
    titleEl.textContent = copy.title;
    summaryEl.textContent = copy.summary;
    accountLink.textContent = copy.accountLabel;
    upgradeLink.textContent = copy.upgradeLabel;
    langBtn.textContent = lang === "zh" ? "EN" : "中文";
    if (
      payload.slots_used !== undefined &&
      payload.slots_limit !== undefined &&
      payload.error_code === "MACHINE_LIMIT_REACHED"
    ) {
      quotaEl.setAttribute("style", "margin:0 0 10px 0;font-size:13px;color:#fcd34d;display:block;");
      quotaEl.textContent =
        lang === "zh"
          ? `当前已用授权席位：${payload.slots_used}/${payload.slots_limit} 席`
          : `Seats used: ${payload.slots_used}/${payload.slots_limit}`;
    }
    if (keyInput && saveBtn) {
      keyInput.placeholder = lang === "zh" ? "输入个人 API Key (qf_...)" : "Paste QuantFunc API key (qf_...)";
      saveBtn.textContent = lang === "zh" ? "保存 Key" : "Save Key";
    }
    if (currentDeviceId) {
      deviceIdRow.setAttribute(
        "style",
        "margin:0 0 12px 0;padding:8px 10px;border-radius:8px;background:#121620;border:1px solid #262d3b;" +
          "display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-size:12px;color:#cbd5e1;",
      );
      deviceIdLabel.textContent = lang === "zh" ? "本机设备 ID：" : "Device ID:";
      deviceIdCode.textContent = currentDeviceId;
      deviceIdCopyBtn.textContent = deviceIdCopied
        ? lang === "zh"
          ? "已复制"
          : "Copied"
        : lang === "zh"
          ? "复制"
          : "Copy";
      deviceIdHint.textContent =
        lang === "zh"
          ? "可在官网账户页对应此匿名设备 ID。"
          : "Match this anonymous ID in your Account portal.";
    }
  };

  deviceIdCopyBtn.addEventListener("click", async () => {
    if (!currentDeviceId) {
      return;
    }
    const writeText = navigator?.clipboard?.writeText;
    if (typeof writeText !== "function") {
      return;
    }
    try {
      await writeText.call(navigator.clipboard, currentDeviceId);
      deviceIdCopied = true;
      applyCopy();
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  });

  langBtn.addEventListener("click", () => {
    lang = lang === "zh" ? "en" : "zh";
    applyCopy();
  });

  applyCopy();

  card.appendChild(headerRow);
  card.appendChild(codeBadge);
  card.appendChild(summaryEl);
  card.appendChild(quotaEl);
  card.appendChild(deviceIdRow);
  card.appendChild(detailEl);
  if (formBox) {
    card.appendChild(formBox);
  }
  card.appendChild(actionsRow);
  overlay.appendChild(card);

  overlay.addEventListener("click", (ev) => {
    if (ev.target === overlay) {
      closeActiveModal(true);
    }
  });

  escapeHandler = (ev) => {
    if (ev?.key === "Escape") {
      closeActiveModal(true);
    }
  };
  if (typeof document.addEventListener === "function") {
    document.addEventListener("keydown", escapeHandler);
  }

  document.body.appendChild(overlay);
  activeModalEl = overlay;
  if (!currentDeviceId && typeof api?.fetchApi === "function") {
    Promise.resolve(api.fetchApi(API_KEY_ROUTE))
      .then((res) => (res?.ok ? res.json() : {}))
      .then((answer) => {
        const fetched = sanitizeDeviceId(answer?.device_id);
        if (fetched && activeModalEl === overlay) {
          currentDeviceId = fetched;
          applyCopy();
        }
      })
      .catch(() => {});
  }
  return true;
}

export function handleAuthGuidancePayload(rawPayload) {
  const payload = normalizeGuidancePayload(rawPayload);
  if (!payload) {
    return false;
  }
  const now = Date.now();
  if (lastEventKey === payload.error_code && now - lastEventAt < DEDUP_WINDOW_MS) {
    return false;
  }
  lastEventKey = payload.error_code;
  lastEventAt = now;
  return renderAuthGuidanceModal(payload);
}

export function handleExecutionErrorDetail(rawDetail) {
  const detail = rawDetail && typeof rawDetail === "object" ? rawDetail : { exception_message: rawDetail };
  const parsed = parseAuthGuidance(detail.exception_message ?? detail.message ?? "");
  if (!parsed) {
    return false;
  }
  return handleAuthGuidancePayload(parsed);
}

app.registerExtension({
  name: "QuantFunc.AuthGuidance",
  setup() {
    if (typeof api?.addEventListener !== "function") {
      return;
    }
    api.addEventListener("quantfunc.auth_guidance", (ev) => {
      handleAuthGuidancePayload(ev?.detail ?? ev);
    });
    api.addEventListener("execution_error", (ev) => {
      handleExecutionErrorDetail(ev?.detail ?? ev);
    });
  },
});
