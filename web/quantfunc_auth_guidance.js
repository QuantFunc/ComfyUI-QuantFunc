import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const API_KEY_ROUTE = "/quantfunc/api_key";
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
        "Your 7-day GPU trial for commercial acceleration / multi-GPU features has ended. Single-GPU open/free models remain free. Subscribe on QuantFunc and set your API key in the loader api_key field, QUANTFUNC_API_KEY, or config.json to continue.",
      upgradeLabel: "View Plans & Subscribe",
      accountLabel: "Manage Account & Keys",
    },
    zh: {
      title: "QuantFunc 7 天免费试用已结束",
      summary:
        "本机商用加速 / 多卡并行的 7 天试用已结束（单卡免费与非商用模型仍可永久免费使用）。请订阅套餐并在加载器 api_key 栏、QUANTFUNC_API_KEY 或 config.json 中填写您的 API Key 以继续使用。",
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
        "An active QuantFunc API key is required for this resource or offline multi-GPU activation. Set your personal API key (qf_...) in the loader api_key field, QUANTFUNC_API_KEY, or config.json, or inspect your account.",
      upgradeLabel: "View Plans",
      accountLabel: "Open Account & API Keys",
    },
    zh: {
      title: "需要 QuantFunc API Key",
      summary:
        "当前资源或授权模式需要有效的个人 QuantFunc API Key。请在加载器 api_key 栏、QUANTFUNC_API_KEY 或 config.json 中填写您的 API Key（qf_...），或前往账户页面查看。",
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
        `Your QuantFunc API key is invalid or expired. Please sign in at ${DEFAULT_ACCOUNT_URL} to purchase a valid license (${DEFAULT_UPGRADE_URL}), or update the loader api_key field, QUANTFUNC_API_KEY, or config.json.`,
      upgradeLabel: "View Plans & Purchase",
      accountLabel: "Sign In & Manage Account",
    },
    zh: {
      title: "API Key 无效或已失效",
      summary:
        `您的 QuantFunc API Key 无效或已失效。请登录官网（${DEFAULT_ACCOUNT_URL}）购买有效授权（${DEFAULT_UPGRADE_URL}），或在加载器 api_key 栏、QUANTFUNC_API_KEY 或 config.json 中更新有效密钥。`,
      upgradeLabel: "查看套餐并购买",
      accountLabel: "登录官网账户",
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
  TRIAL_ACCOUNT_LOGIN_REQUIRED: {
    requiresApiKey: true,
    action: "sign_in_and_set_api_key",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "QuantFunc Account Sign-In Required for Trial",
      summary:
        "Please sign in to your QuantFunc account to activate the 7-day GPU trial, then set your API key (qf_...) in the loader api_key field, QUANTFUNC_API_KEY, or config.json.",
      upgradeLabel: "View Plans",
      accountLabel: "Sign In & Get API Key",
    },
    zh: {
      title: "需要登录 QuantFunc 账号以启用试用",
      summary:
        "请先登录 QuantFunc 账号以激活 7 天试用，并在加载器 api_key 栏、QUANTFUNC_API_KEY 或 config.json 中填写您的 API Key（qf_...）。",
      upgradeLabel: "查看套餐",
      accountLabel: "登录并获取 API Key",
    },
  },
  EMAIL_VERIFICATION_REQUIRED: {
    requiresApiKey: false,
    action: "verify_email",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Email Verification Required",
      summary:
        "Please verify your email address in your QuantFunc account before starting a trial or accessing commercial features.",
      upgradeLabel: "View Plans",
      accountLabel: "Verify Email in Account",
    },
    zh: {
      title: "需要完成邮箱验证",
      summary:
        "请先在 QuantFunc 账户中心完成邮箱验证，验证后即可开始试用或使用商用加速功能。",
      upgradeLabel: "查看套餐",
      accountLabel: "前往账户验证邮箱",
    },
  },
  DISPOSABLE_EMAIL_NOT_ALLOWED: {
    requiresApiKey: false,
    action: "use_standard_email",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "Standard Email Address Required",
      summary:
        "Disposable or temporary email addresses cannot be used to activate a QuantFunc trial. Please register with a standard email address in your account portal.",
      upgradeLabel: "View Plans",
      accountLabel: "Open Account Portal",
    },
    zh: {
      title: "请使用常规邮箱地址",
      summary:
        "不支持使用临时或一次性邮箱激活 QuantFunc 试用，请更换为常规邮箱地址后重试。",
      upgradeLabel: "查看套餐",
      accountLabel: "前往账户中心",
    },
  },
  LICENSE_USER_MISMATCH: {
    requiresApiKey: true,
    action: "check_api_key",
    upgradeUrl: DEFAULT_UPGRADE_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "License Does Not Match Active API Key",
      summary:
        "The cached offline license belongs to a different QuantFunc account than the active API key. Verify your API key in the loader api_key field, QUANTFUNC_API_KEY, or config.json.",
      upgradeLabel: "View Plans",
      accountLabel: "Check API Key in Account",
    },
    zh: {
      title: "本地授权与当前 API Key 账号不匹配",
      summary:
        "本机缓存的离线授权文件与当前配置的 API Key 属于不同账号。请核对加载器 api_key 栏、QUANTFUNC_API_KEY 或 config.json 中的密钥。",
      upgradeLabel: "查看套餐",
      accountLabel: "前往账户核对 Key",
    },
  },
  LIC_FILE_SECURITY: {
    requiresApiKey: false,
    action: "fix_license_file_permissions",
    upgradeUrl: DEFAULT_INSTALL_URL,
    accountUrl: DEFAULT_ACCOUNT_URL,
    en: {
      title: "License File Permission Check Failed",
      summary:
        "The local QuantFunc license file failed security checks (for example, overly broad file permissions or an unsafe link). Follow the install guide to fix permissions or remove and re-issue the file.",
      upgradeLabel: "Install & Permission Guide",
      accountLabel: "Manage Account",
    },
    zh: {
      title: "本地授权文件安全权限校验未通过",
      summary:
        "本机 QuantFunc 授权文件未通过安全校验（例如权限过宽或存在不安全链接）。请参考安装指引修复文件权限，或重新签发授权文件。",
      upgradeLabel: "安装与权限修复指引",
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
  if (!authority || authority.includes("@") || authority.includes(":")) {
    return false;
  }
  const host = authority.toLowerCase();
  if (!ALLOWED_GUIDANCE_HOSTS.has(host)) {
    return false;
  }
  const suffix = rest.slice(cut);
  if (suffix.includes("%") || suffix.includes("\\") || suffix.includes("..")) {
    return false;
  }
  if (!suffix) {
    return true;
  }
  if (suffix[0] === "?" || suffix[0] === "#") {
    return GUIDANCE_URL_SUFFIX_RE.test("/" + suffix);
  }
  return GUIDANCE_URL_SUFFIX_RE.test(suffix);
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
    .replace(API_KEY_ANY_RE, "qf_***");
}

export function sanitizeDeviceId(value) {
  const s = String(value ?? "").trim().toLowerCase();
  return DEVICE_ID_RE.test(s) ? s : "";
}

function sanitizeAction(action) {
  const s = String(action ?? "").trim();
  return /^[a-z0-9_]{1,64}$/.test(s) ? s : "";
}

export function parseAuthGuidance(detail) {
  const raw = redactApiKeys(detail).trim();
  if (!raw || raw.includes("\n") || raw.includes("\r")) {
    return null;
  }
  const m = GUIDANCE_PREFIX_RE.exec(raw);
  if (!m) {
    return null;
  }
  const code = m[1];
  const meta = CODE_META[code];
  const msg = redactApiKeys(m[2]).trim();
  const upgradeUrl = sanitizeGuidanceUrl(m[3], meta ? meta.upgradeUrl : DEFAULT_UPGRADE_URL);
  const accountUrl = sanitizeGuidanceUrl(m[4], meta ? meta.accountUrl : DEFAULT_ACCOUNT_URL);
  const out = {
    error_code: code,
    known_code: Boolean(meta),
    requires_api_key: meta ? meta.requiresApiKey : false,
    action: meta ? meta.action : "",
    message: msg,
    upgrade_url: upgradeUrl,
    account_url: accountUrl,
  };
  const slotsM = /(\d+)\s*\/\s*(\d+)\s*(?:seats|slots|machines)/i.exec(msg);
  if (slotsM) {
    out.slots_used = Number.parseInt(slotsM[1], 10);
    out.slots_limit = Number.parseInt(slotsM[2], 10);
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

export function buildGuidanceNotice(rawPayload) {
  const payload = normalizeGuidancePayload(rawPayload);
  if (!payload) {
    return null;
  }
  const lang = detectLang(payload);
  const meta = CODE_META[payload.error_code];
  const copy = meta ? meta[lang] || meta.en : unknownCopy(lang);
  const isZh = lang === "zh";
  const quotaText =
    payload.slots_used !== undefined && payload.slots_limit !== undefined
      ? isZh
        ? `当前已用授权席位：${payload.slots_used}/${payload.slots_limit} 席`
        : `Seats used: ${payload.slots_used}/${payload.slots_limit}`
      : "";
  const trialText = payload.trial_ended_at
    ? isZh
      ? `试用到期时间：${payload.trial_ended_at}`
      : `Trial ended: ${payload.trial_ended_at}`
    : "";
  const deviceLabel = isZh ? "本机设备 ID：" : "Device ID:";
  const lines = [
    `[QuantFunc] ${copy.title} (${payload.error_code})`,
    copy.summary,
  ];
  if (payload.message) {
    lines.push(payload.message);
  }
  if (quotaText) {
    lines.push(quotaText);
  }
  if (trialText) {
    lines.push(trialText);
  }
  if (payload.device_id) {
    lines.push(`${deviceLabel} ${payload.device_id}`);
  }
  lines.push(`${copy.upgradeLabel}: ${payload.upgrade_url}`);
  lines.push(`${copy.accountLabel}: ${payload.account_url}`);
  return {
    code: payload.error_code,
    lang,
    requires_api_key: payload.requires_api_key,
    title: copy.title,
    summary: copy.summary,
    message: payload.message,
    quotaText,
    trialText,
    deviceLabel,
    deviceId: payload.device_id,
    upgradeUrl: payload.upgrade_url,
    accountUrl: payload.account_url,
    text: lines.join("\n"),
  };
}

export function formatConsoleGuidance(rawPayload) {
  return buildGuidanceNotice(rawPayload)?.text ?? "";
}

let lastEventKey = "";
let lastEventAt = 0;

export function closeActiveModal(resetDedup = false) {
  if (resetDedup) {
    lastEventKey = "";
    lastEventAt = 0;
  }
}

function logAuthGuidanceToConsole(payload) {
  const notice = buildGuidanceNotice(payload);
  if (!notice) {
    return false;
  }
  if (typeof console !== "undefined" && typeof console.warn === "function") {
    console.warn(notice.text);
  }
  if (!notice.deviceId && typeof api?.fetchApi === "function") {
    Promise.resolve(api.fetchApi(API_KEY_ROUTE))
      .then((res) => (res?.ok ? res.json() : {}))
      .then((answer) => {
        const fetched = sanitizeDeviceId(answer?.device_id);
        if (fetched && typeof console !== "undefined" && typeof console.warn === "function") {
          console.warn(`[QuantFunc] ${notice.deviceLabel} ${fetched}`);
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
  return logAuthGuidanceToConsole(payload);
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
