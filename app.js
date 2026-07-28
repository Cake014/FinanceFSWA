/**
 * LifeWealth Pro v3 - Main Application Logic
 * 金融工学エンジン + ライフステージ支援 + 初心者UX + データ安全性
 *
 * 単位規約: 金額は全て「万円」で保持。表示は formatJPY(万円) に一本化(内部で ×10,000)。
 * 例外: 時給のみ「円」で入力し、月額換算時に万円へ変換する。
 *
 * 金融純関数(FINANCE)は window/DOM に依存せず、末尾で条件付き module.exports する。
 * これにより Node からユニットテスト可能(ビルド不要)。
 */

/* ==================== 0. CONFIG & CONSTANTS ==================== */

const SCHEMA_VERSION = 3;
const STORAGE_KEY = 'lifewealthData';
const STORAGE_KEY_BAK = 'lifewealthData.bak';
const STORAGE_KEY_TRASH = 'lifewealthData.trash';

// ブラウザ(window)/Node(globalThis) 両対応。onclick 用のグローバル関数登録に使用。
const G = (typeof window !== 'undefined') ? window : globalThis;

// 資産クラス(年率)。前提値は長期の一般的な想定であり保証値ではない(免責をUIに表示)。
const ASSET_KEYS = ['domestic_stock', 'developed_stock', 'emerging_stock', 'domestic_bond', 'developed_bond', 'reit', 'cash'];
const ASSET_NAMES = {
    domestic_stock: '国内株式', developed_stock: '先進国株式', emerging_stock: '新興国株式',
    domestic_bond: '国内債券', developed_bond: '先進国債券', reit: 'REIT(不動産)', cash: '現金'
};
// 期待リターン μ とボラティリティ σ (ASSET_KEYS の順)
const MUS = [0.05, 0.06, 0.07, 0.005, 0.02, 0.045, 0.001];
const VOLS = [0.18, 0.185, 0.24, 0.03, 0.07, 0.16, 0.001];
// 相関行列(対称)。半正定値性はテストで Cholesky により検証。
const CORR = [
    [1.00, 0.70, 0.60, -0.10, 0.10, 0.55, 0.00],
    [0.70, 1.00, 0.72, -0.10, 0.10, 0.55, 0.00],
    [0.60, 0.72, 1.00, -0.10, 0.10, 0.45, 0.00],
    [-0.10, -0.10, -0.10, 1.00, 0.35, 0.05, 0.00],
    [0.10, 0.10, 0.10, 0.35, 1.00, 0.15, 0.00],
    [0.55, 0.55, 0.45, 0.05, 0.15, 1.00, 0.00],
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00]
];

// リスク許容度別モデルポートフォリオ(合計=1)。厳密最適化ではなく「モデル配分」。
const MODEL_PORTFOLIOS = {
    safe: { domestic_bond: 0.35, developed_bond: 0.20, domestic_stock: 0.12, developed_stock: 0.13, cash: 0.20 },
    balanced: { developed_stock: 0.30, domestic_stock: 0.15, developed_bond: 0.17, domestic_bond: 0.13, reit: 0.10, cash: 0.15 },
    aggressive: { developed_stock: 0.40, domestic_stock: 0.17, emerging_stock: 0.10, developed_bond: 0.10, reit: 0.13, cash: 0.10 },
    'ultra-aggressive': { developed_stock: 0.45, domestic_stock: 0.15, emerging_stock: 0.18, reit: 0.12, developed_bond: 0.05, cash: 0.05 }
};

const RISK_LABEL = { safe: '安全型', balanced: 'バランス型', aggressive: '積極型', 'ultra-aggressive': '超積極型' };
const RISK_STARS = { safe: 2, balanced: 3, aggressive: 4, 'ultra-aggressive': 5 };


/* ==================== 1. FINANCE (pure functions) ==================== */

function boxMuller() {
    let u1 = Math.random();
    const u2 = Math.random();
    if (u1 < 1e-12) u1 = 1e-12;
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

// 収入(手取り月額・万円)。税の二重控除は行わない(入力は手取り前提)。
function monthlyIncomeManYen(incomes, hourlyIncomes) {
    let man = 0;
    if (Array.isArray(incomes)) {
        incomes.forEach(inc => { man += (parseFloat(inc.amount) || 0); });
    }
    if (Array.isArray(hourlyIncomes)) {
        hourlyIncomes.forEach(inc => {
            const hourly = parseFloat(inc.hourly) || 0;      // 円
            const shifts = parseFloat(inc.shifts) || 0;      // 回/週
            const hps = parseFloat(inc.hoursPerShift) || 0;  // h/回
            man += (hourly * shifts * hps * 4.33) / 10000;   // 円→万円
        });
    }
    return man;
}

// 幾何ブラウン運動(対数正規) × 月次ステップ。金額は万円。
// 戻り値: { labels[], p5[], p25[], p50[], p75[], p95[] } (年次チェックポイント)
function runMonteCarlo(initialManYen, monthlyManYen, years, mu, sigma, sims = 1000) {
    const dt = 1 / 12;
    const months = Math.max(0, Math.round(years * 12));
    const drift = (mu - (sigma * sigma) / 2) * dt;
    const volStep = sigma * Math.sqrt(dt);
    const checkpoints = years + 1;
    const byYear = Array.from({ length: checkpoints }, () => []);

    for (let s = 0; s < sims; s++) {
        let bal = initialManYen;
        byYear[0].push(bal);
        for (let m = 1; m <= months; m++) {
            const growth = Math.exp(drift + volStep * boxMuller());
            bal = (bal + monthlyManYen) * growth;
            if (bal < 0) bal = 0;
            if (m % 12 === 0) {
                const y = m / 12;
                if (y < checkpoints) byYear[y].push(bal);
            }
        }
    }

    const pct = (arr, p) => {
        if (!arr.length) return 0;
        const a = [...arr].sort((x, y) => x - y);
        return a[Math.min(a.length - 1, Math.floor(a.length * p))];
    };
    const res = { labels: [], p5: [], p25: [], p50: [], p75: [], p95: [] };
    for (let y = 0; y < checkpoints; y++) {
        res.labels.push(`${y}年`);
        res.p5.push(pct(byYear[y], 0.05));
        res.p25.push(pct(byYear[y], 0.25));
        res.p50.push(pct(byYear[y], 0.50));
        res.p75.push(pct(byYear[y], 0.75));
        res.p95.push(pct(byYear[y], 0.95));
    }
    return res;
}

// 共分散行列 Σ_ij = ρ_ij σ_i σ_j
function buildCovariance(corr, vols) {
    const n = vols.length;
    const cov = [];
    for (let i = 0; i < n; i++) {
        cov.push([]);
        for (let j = 0; j < n; j++) {
            cov[i].push(corr[i][j] * vols[i] * vols[j]);
        }
    }
    return cov;
}

// Cholesky 分解。半正定値でなければ null を返す(PSD 検証に使用)。
function cholesky(A) {
    const n = A.length;
    const L = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
        for (let j = 0; j <= i; j++) {
            let sum = 0;
            for (let k = 0; k < j; k++) sum += L[i][k] * L[j][k];
            if (i === j) {
                const d = A[i][i] - sum;
                if (d < -1e-9) return null;
                L[i][j] = Math.sqrt(Math.max(d, 0));
            } else {
                L[i][j] = L[j][j] > 0 ? (A[i][j] - sum) / L[j][j] : 0;
            }
        }
    }
    return L;
}

function weightsToVector(weights) {
    return ASSET_KEYS.map(k => weights[k] || 0);
}

// ポートフォリオ統計。riskFree は年率。
function portfolioStats(weights, riskFree = 0.001) {
    const w = weightsToVector(weights);
    const cov = buildCovariance(CORR, VOLS);
    let mu = 0;
    for (let i = 0; i < w.length; i++) mu += w[i] * MUS[i];
    let variance = 0;
    for (let i = 0; i < w.length; i++) {
        for (let j = 0; j < w.length; j++) {
            variance += w[i] * w[j] * cov[i][j];
        }
    }
    if (variance < 0) variance = 0;
    const vol = Math.sqrt(variance);
    const sharpe = vol > 0 ? (mu - riskFree) / vol : 0;
    const var95 = mu - 1.645 * vol; // 1年・95% パラメトリックVaR(リターン分位点)
    return { mu, vol, sharpe, var95, weights };
}

function getModelPortfolio(level) {
    return MODEL_PORTFOLIOS[level] || MODEL_PORTFOLIOS.balanced;
}

// 効率的フロンティア近似: ランダムなロングオンリー配分をサンプリング
function sampleFrontier(riskFree = 0.001, samples = 500) {
    const pts = [];
    const n = ASSET_KEYS.length;
    for (let s = 0; s < samples; s++) {
        const raw = ASSET_KEYS.map(() => -Math.log(Math.random() + 1e-9));
        const sum = raw.reduce((a, b) => a + b, 0);
        const weights = {};
        ASSET_KEYS.forEach((k, i) => { weights[k] = raw[i] / sum; });
        const st = portfolioStats(weights, riskFree);
        pts.push({ vol: st.vol, ret: st.mu });
    }
    return pts;
}

// FIRE 必要額(万円) = 年間支出(万円) / 取り崩し率  (4% → ×25)
function fireTarget(annualExpenseManYen, withdrawalRate = 0.04) {
    if (!withdrawalRate || withdrawalRate <= 0) withdrawalRate = 0.04;
    return annualExpenseManYen / withdrawalRate;
}


/* ==================== 2. FORMAT & UTIL ==================== */

function formatJPY(manYen) {
    if (manYen === null || manYen === undefined || isNaN(manYen)) return '¥0';
    return '¥' + Math.round(manYen * 10000).toLocaleString('ja-JP');
}

// チャート軸などの短縮表記
function formatCompact(manYen) {
    if (isNaN(manYen)) return '0';
    const v = Math.round(manYen);
    if (Math.abs(v) >= 10000) {
        const oku = v / 10000;
        return (Math.abs(oku) % 1 === 0 ? oku.toFixed(0) : oku.toFixed(1)) + '億';
    }
    return v.toLocaleString('ja-JP') + '万';
}

function escapeHTML(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#039;');
}

function uid(prefix = 'id') {
    return prefix + '_' + Math.random().toString(36).slice(2, 9);
}

function clone(obj) { return JSON.parse(JSON.stringify(obj)); }

function currentYM() {
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}`;
}


/* ==================== 3. STATE MANAGEMENT & PERSISTENCE ==================== */

const defaultState = {
    schemaVersion: SCHEMA_VERSION,
    profile: { name: 'ユーザー', age: 30, lifeStage: 'career', manualStage: 'auto', partner: 'single', children: 0 },
    incomes: [{ type: 'salary', amount: 30 }], // 万円/月(手取り)
    hourlyIncomes: [],                          // { jobName, hourly(円), shifts, hoursPerShift }
    expenses: 20,        // 万円/月
    cash: 150,           // 万円: 現金・預金
    investments: 350,    // 万円: 投資資産
    debts: 0,            // 万円
    riskTolerance: { score: 8, level: 'balanced' },
    withdrawalRate: 0.04,
    assumptions: { riskFree: 0.001, inflation: 0.02 },
    goals: [],
    lifeEvents: [],
    actionItems: [],
    assetHistory: [],      // { ym, total(万円) }
    contributions: [],     // { ym, amount(万円) } 今月いくら積み立てたか
    preferences: null,     // 趣向診断の結果 { effort, theme, fx, gold, purpose }
    planMonthly: null,     // プラン算出に使う毎月の積立額(万円)
    onboardingComplete: false,
    uiMode: 'beginner'
};

function migrate(obj) {
    if (!obj || typeof obj !== 'object') return null;
    const s = clone(obj);
    // v2(またはそれ以前) → v3: assets を cash/investments に分解
    if (s.schemaVersion == null || s.schemaVersion < 3) {
        if (typeof s.assets === 'number' && s.cash == null && s.investments == null) {
            s.cash = Math.round(s.assets * 0.3);
            s.investments = s.assets - s.cash;
        }
        // 旧: incomes に withholding/soleProprietor フラグ → 手取り前提のため無視(残ってもOK)
    }
    s.schemaVersion = SCHEMA_VERSION;
    return s;
}

function normalize(s) {
    const out = Object.assign({}, clone(defaultState), s);
    out.profile = Object.assign({}, defaultState.profile, s.profile || {});
    out.riskTolerance = Object.assign({}, defaultState.riskTolerance, s.riskTolerance || {});
    out.assumptions = Object.assign({}, defaultState.assumptions, s.assumptions || {});
    ['incomes', 'hourlyIncomes', 'goals', 'lifeEvents', 'actionItems', 'assetHistory', 'contributions'].forEach(k => {
        if (!Array.isArray(out[k])) out[k] = [];
    });
    if (!Array.isArray(out.incomes) || out.incomes.length === 0) out.incomes = clone(defaultState.incomes);
    return out;
}

function loadState() {
    for (const key of [STORAGE_KEY, STORAGE_KEY_BAK]) {
        try {
            const raw = localStorage.getItem(key);
            if (raw) {
                const migrated = migrate(JSON.parse(raw));
                if (migrated) return normalize(migrated);
            }
        } catch (e) {
            console.error('loadState failed for', key, e);
        }
    }
    return clone(defaultState);
}

function saveState() {
    try {
        const prev = localStorage.getItem(STORAGE_KEY);
        if (prev) {
            try { localStorage.setItem(STORAGE_KEY_BAK, prev); } catch (e) { /* backup best-effort */ }
        }
        localStorage.setItem(STORAGE_KEY, JSON.stringify(appState));
    } catch (e) {
        console.error('saveState failed', e);
        if (typeof showToast === 'function') {
            showToast('保存に失敗しました(ブラウザの容量不足かもしれません)。設定からデータを書き出して保管してください。', 'error', 7000);
        }
    }
}

function exportData() {
    try {
        const blob = new Blob([JSON.stringify(appState, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `lifewealth_backup_${new Date().toISOString().slice(0, 10)}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast('データを JSON ファイルに書き出しました。', 'success');
    } catch (e) {
        showToast('書き出しに失敗しました。', 'error');
    }
}

function importData(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
        try {
            const parsed = JSON.parse(reader.result);
            const migrated = migrate(parsed);
            if (!migrated || typeof migrated !== 'object' || !migrated.profile) throw new Error('invalid');
            Object.assign(appState, normalize(migrated));
            saveState();
            showToast('データを読み込みました。画面を更新します。', 'success');
            setTimeout(() => location.reload(), 700);
        } catch (e) {
            showToast('読み込みに失敗しました。ファイルが壊れているか、形式が正しくありません。', 'error', 7000);
        }
    };
    reader.onerror = () => showToast('ファイルの読み取りに失敗しました。', 'error');
    reader.readAsText(file);
}

function resetState() {
    try { localStorage.setItem(STORAGE_KEY_TRASH, JSON.stringify(appState)); } catch (e) { /* ignore */ }
    try {
        localStorage.removeItem(STORAGE_KEY);
        localStorage.removeItem(STORAGE_KEY_BAK);
    } catch (e) { /* ignore */ }
    Object.assign(appState, clone(defaultState));
    saveState();
    showUndoToast('すべてのデータをリセットしました。', '元に戻す', restoreTrash, 6000);
    setTimeout(() => { initApp(); }, 300);
}

function restoreTrash() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY_TRASH);
        if (raw) {
            localStorage.setItem(STORAGE_KEY, raw);
            showToast('リセット前の状態に復元しました。', 'success');
            setTimeout(() => location.reload(), 500);
        } else {
            showToast('復元できるデータがありません。', 'warning');
        }
    } catch (e) {
        showToast('復元に失敗しました。', 'error');
    }
}

// 前月比のための資産スナップショット
function recordAssetSnapshot() {
    const total = getTotalAssets();
    const ym = currentYM();
    if (!Array.isArray(appState.assetHistory)) appState.assetHistory = [];
    const existing = appState.assetHistory.find(h => h.ym === ym);
    if (existing) existing.total = total;
    else appState.assetHistory.push({ ym, total });
    if (appState.assetHistory.length > 60) appState.assetHistory = appState.assetHistory.slice(-60);
    saveState();
}

function getAssetsDeltaPct() {
    const hist = appState.assetHistory || [];
    if (hist.length < 2) return null;
    const prev = hist[hist.length - 2].total;
    const cur = hist[hist.length - 1].total;
    if (!prev || prev === 0) return null;
    return ((cur - prev) / prev) * 100;
}

const appState = (typeof localStorage !== 'undefined') ? loadState() : clone(defaultState);


/* ==================== 4. DERIVED STATE HELPERS ==================== */

function getTotalAssets() { return (parseFloat(appState.cash) || 0) + (parseFloat(appState.investments) || 0); }
function getMonthlyIncome() { return monthlyIncomeManYen(appState.incomes, appState.hourlyIncomes); }
function getAnnualIncome() { return getMonthlyIncome() * 12; }
function getAnnualExpense() { return (parseFloat(appState.expenses) || 0) * 12; }
function getMonthlySaving() { return getMonthlyIncome() - (parseFloat(appState.expenses) || 0); }
function getFireTarget() { return fireTarget(getAnnualExpense(), appState.withdrawalRate); }
function getEmergencyFund() { return (parseFloat(appState.expenses) || 0) * 6; }


/* ==================== 5. LIFE STAGE ENGINE ==================== */

const lifeStages = {
    student: { id: 'student', name: '学生', range: [15, 22], icon: '🎓', desc: '金融リテラシーの基礎を身につける時期です。', targetSaving: 10 },
    new_adult: { id: 'new_adult', name: '新社会人', range: [22, 27], icon: '🌱', desc: '自立と少額からの資産形成スタート時期です。', targetSaving: 15 },
    career: { id: 'career', name: 'キャリア形成期', range: [27, 35], icon: '💼', desc: '収入増と積極的資産拡大のフェーズです。', targetSaving: 20 },
    partner: { id: 'partner', name: 'パートナーシップ期', range: [25, 40], icon: '🤝', desc: '家計の統合と共同での目標設定の時期です。', targetSaving: 20 },
    parent: { id: 'parent', name: '子育て期', range: [28, 50], icon: '👨‍👩‍👧', desc: '教育費と老後資金のバランス取りが重要な時期です。', targetSaving: 15 },
    senior_career: { id: 'senior_career', name: 'キャリア充実期', range: [40, 55], icon: '⭐', desc: '収入がピークを迎え、資産形成のラストスパートです。', targetSaving: 25 },
    pre_retire: { id: 'pre_retire', name: 'プレリタイア期', range: [50, 65], icon: '🌅', desc: '退職を見据えた資産の守りと出口戦略の構築期です。', targetSaving: 25 },
    retire: { id: 'retire', name: 'リタイア期', range: [60, 100], icon: '🏖️', desc: '資産を取り崩しながら人生を楽しむ時期です。', targetSaving: 0 }
};

function determineLifeStage(age, manualOverride = 'auto') {
    if (manualOverride !== 'auto' && lifeStages[manualOverride]) return manualOverride;
    if (age < 22) return 'student';
    if (age < 27) return 'new_adult';
    if (age < 35) return 'career';
    if (age < 50) return 'parent';
    if (age < 60) return 'pre_retire';
    return 'retire';
}

function updateLifeStage() {
    appState.profile.lifeStage = determineLifeStage(appState.profile.age, appState.profile.manualStage);
    saveState();
}

function getStageInfo() { return lifeStages[appState.profile.lifeStage] || lifeStages.career; }


/* ==================== 6. GLOSSARY & EDUCATION CONTENT ==================== */

const GLOSSARY = {
    '複利': '元本だけでなく、増えた利子にもさらに利子がつくこと。時間が経つほど雪だるま式に増える。',
    'ボラティリティ': '値動きの大きさ(ブレ幅)のこと。大きいほどリスク(不確実性)が高い。',
    'シャープレシオ': '取ったリスクに対してどれだけ効率よくリターンを得られたかの指標。高いほど効率的。',
    'インデックスファンド': '日経平均やS&P500などの指数に連動する投資信託。低コストで分散できる。',
    'VaR': 'Value at Risk。ある確率(例:95%)で、1年間に最大どれくらい下がりうるかの目安。',
    'リバランス': '値動きで崩れた資産配分を、元の目標比率に戻す調整のこと。',
    'ドルコスト平均法': '毎月一定額を買い続ける方法。高い時は少なく、安い時は多く買え、平均取得単価が安定する。',
    'アセットアロケーション': '株式・債券などにどう資産を配分するか。長期リターンの大半を決める最重要要素。',
    '生活防衛資金': '万一の失業や病気に備える現金。生活費の3〜6ヶ月分が目安。',
    'NISA': '運用益が非課税になる制度。新NISAは年間360万円まで、非課税枠は生涯1,800万円。',
    'iDeCo': '掛金が全額所得控除される私的年金制度。原則60歳まで引き出せない。',
    '信託報酬': '投資信託を保有している間、毎年かかる運用コスト。低いほどリターンが残る。',
    '為替リスク': '外貨建て資産で、円高・円安により円換算額が変動するリスク。',
    '4%ルール': '資産の4%を年間取り崩す出口戦略。年間支出の25倍あれば資産が長持ちしやすいとされる。',
    '効率的フロンティア': '同じリスクで最大のリターン(または同じリターンで最小のリスク)となる配分の集合。'
};

const eduData = [
    { tier: '入門', items: [
        { id: 'e1', title: 'お金の基本' }, { id: 'e2', title: '貯蓄と投資の違い' },
        { id: 'e3', title: 'インフレの影響' }, { id: 'e4', title: '72の法則' }
    ]},
    { tier: '初級', items: [
        { id: 'e5', title: '証券口座とは' }, { id: 'e6', title: 'NISA・iDeCo入門' },
        { id: 'e7', title: '投資信託とETF' }, { id: 'e8', title: '手数料の見方' }
    ]},
    { tier: '中級', items: [
        { id: 'e9', title: 'アセットアロケーション' }, { id: 'e10', title: 'ドルコスト平均法' },
        { id: 'e11', title: 'リバランス' }, { id: 'e12', title: '為替リスク' }
    ]},
    { tier: '上級', items: [
        { id: 'e13', title: '4%ルール' }, { id: 'e14', title: '税金最適化' },
        { id: 'e15', title: 'ボンドテント戦略' }, { id: 'e16', title: '不動産活用' }
    ]}
];

const EDU_CONTENT = {
    e1: { why: 'お金の流れ(収入・支出・資産・負債)を把握することが、あらゆる資産形成の出発点だからです。', summary: ['収入 − 支出 = 貯蓄。この差を最大化する', '資産(増えるもの)と負債(減らすもの)を区別する', 'まず家計の「見える化」から始める'], detail: '家計は「入ってくるお金」「出ていくお金」「持っている資産」「抱えている負債」の4要素で捉えます。支出を把握し、先取りで貯蓄・投資に回す仕組みを作ることが、無理なく続く資産形成の基礎になります。' },
    e2: { why: '現金の貯蓄だけではインフレで実質価値が目減りするため、一部を投資に回す判断が重要だからです。', summary: ['貯蓄=守り(元本維持・流動性)', '投資=攻め(リスクを取り成長を狙う)', '両方をバランスよく使い分ける'], detail: '貯蓄は生活防衛資金や近い将来の出費に、投資は10年以上使わない余剰資金に向いています。目的と時間軸で「守るお金」と「増やすお金」を分けるのがセオリーです。' },
    e3: { why: '物価が上がると同じ現金で買える量が減り、現金の実質価値が静かに目減りするからです。', summary: ['年2%のインフレで現金価値は毎年約2%減', '35年で購買力はおよそ半分に', '株式など実物資産はインフレに強い傾向'], detail: 'インフレは「見えない税金」とも呼ばれます。現金だけで持ち続けると、金利がインフレ率を下回る限り実質的に資産が減ります。一定割合をインフレに強い資産で持つことが対策になります。' },
    e4: { why: '複利で資産が2倍になる年数を暗算でき、利回りの重要性を直感的に理解できるからです。', summary: ['72 ÷ 年利(%) ≒ 資産が2倍になる年数', '年6%なら約12年、年3%なら約24年', '利回りの差が期間を大きく左右する'], detail: '「72の法則」は複利の効果を素早く見積もる目安です。例えば年利6%なら72÷6=12年で資産が倍増します。低い利回りとの差が長期で大きな違いを生むことがわかります。' },
    e5: { why: '証券口座は投資を始めるための「入れ物」であり、選び方でコストと商品の幅が変わるからです。', summary: ['ネット証券は手数料が安く商品が豊富', 'SBI・楽天などが定番', 'NISA口座は1人1金融機関'], detail: '対面型より圧倒的に低コストなネット証券がおすすめです。口座開設は無料で、本人確認書類とマイナンバーがあればオンラインで完結します。まずは総合口座とNISA口座を同時に申し込むのが効率的です。' },
    e6: { why: '運用益への約20%の課税を非課税にでき、手取りリターンを大きく改善できる制度だからです。', summary: ['NISA:運用益が非課税(新NISAは生涯1,800万円)', 'iDeCo:掛金が全額所得控除(節税)', 'まずNISA、余力でiDeCoが基本'], detail: '新NISAは年間最大360万円・生涯1,800万円まで非課税で運用できます。iDeCoは掛金が所得控除となり節税効果が高い一方、原則60歳まで引き出せません。流動性を重視するならNISAを優先します。' },
    e7: { why: '1本で数百〜数千銘柄に分散でき、初心者が低コストで世界に投資できる手段だからです。', summary: ['投資信託=プロがまとめて運用する詰め合わせ', 'ETF=証券取引所に上場した投資信託', 'インデックス型は低コストで初心者向き'], detail: '投資信託は少額から分散投資でき、自動積立にも向きます。ETFはリアルタイムで売買できますが自分で買付する手間があります。初心者は「全世界株式」や「S&P500」の低コストインデックス投信から始めるのが王道です。' },
    e8: { why: '信託報酬などのコストは確実にリターンを削り、長期では複利で大きな差になるからです。', summary: ['信託報酬は保有中ずっとかかる年コスト', '同じ指数なら低コストを選ぶ', '0.1%の差も30年で無視できない'], detail: 'リターンは不確実ですが、コストは確実なマイナスです。同じ指数に連動するなら信託報酬の低いファンドを選びましょう。購入時手数料が無料(ノーロード)であることも確認します。' },
    e9: { why: '長期リターンの大部分は個別銘柄選びではなく、資産配分(株:債券など)で決まるからです。', summary: ['株式・債券・REITなどにどう配分するかが要', 'リスク許容度と時間軸で配分を決める', '銘柄選びより配分が結果の大半を決める'], detail: '現代ポートフォリオ理論では、値動きの異なる資産を組み合わせることで、リターンを保ちながらリスク(変動)を下げられます。まず自分に合った配分を決め、その中で低コスト商品を選ぶ順番が重要です。' },
    e10: { why: '購入タイミングを分散することで高値づかみを避け、感情に左右されず続けられるからです。', summary: ['毎月一定額を機械的に買い続ける', '価格が安い時ほど多く買える', 'タイミングを計る必要がない'], detail: 'ドルコスト平均法は、一定額を定期的に投資する手法です。相場の上下に一喜一憂せず淡々と積み立てられるため、初心者が最も継続しやすい方法とされています。新NISAの積立枠と相性が良いです。' },
    e11: { why: '放置すると値上がりした資産の比率が膨らみ、意図せずリスクが高まってしまうからです。', summary: ['崩れた配分を目標比率に戻す作業', '年1回など頻度を決めて実施', '「高く売って安く買う」を自動化できる'], detail: 'リバランスは、増えた資産を一部売り、減った資産を買い増して当初の配分に戻すことです。結果的に高値を売り安値を買う規律が働き、リスク水準を一定に保てます。年1回や乖離5%以上で行うのが一般的です。' },
    e12: { why: '外国資産は為替の影響を受け、円高になると円換算のリターンが目減りするからです。', summary: ['円安は外貨資産にプラス、円高はマイナス', '長期・分散で為替の影響は平準化', '為替ヘッジ有無で商品を選べる'], detail: '海外株式や債券に投資すると為替リスクが伴います。短期では為替が大きく効きますが、長期の積立分散では影響が平準化されやすいです。気になる場合は「為替ヘッジあり」の商品も選択肢になります。' },
    e13: { why: '取り崩しすぎによる資産枯渇を避け、リタイア後も資産を長持ちさせる目安になるからです。', summary: ['年間支出の25倍が目標資産額の目安', '毎年資産の約4%を取り崩す', '過去データでは30年以上持つ確率が高い'], detail: '米トリニティ・スタディに基づく経験則で、株式と債券のポートフォリオから年4%(インフレ調整)を取り崩すと、多くのケースで30年間資産が尽きなかったとされます。あくまで目安であり、相場や寿命により調整が必要です。' },
    e14: { why: '同じ運用でも制度と手続き次第で手取りが変わり、税負担を合法的に減らせるからです。', summary: ['NISA/iDeCoの非課税枠を使い切る', '損益通算・繰越控除で課税を圧縮', '売却時期の分散で税負担を平準化'], detail: '課税口座では、損失を他の利益と相殺(損益通算)し、控除しきれない損失は最大3年繰り越せます。まず非課税制度を優先的に活用し、課税口座では売却のタイミングや損出しも検討します。' },
    e15: { why: 'リタイア直後の暴落(順序リスク)は資産寿命を致命的に縮めるため、その回避が重要だからです。', summary: ['リタイア前後は債券・現金を厚めに', '暴落時は安全資産から取り崩す', '数年かけて株式比率を戻していく'], detail: 'ボンドテント戦略は、リタイア直前に債券・現金比率を一時的に高め、リタイア後に徐々に株式比率へ戻す手法です。取り崩し初期に株安が来ても安全資産で耐え、順序リスクを緩和します。' },
    e16: { why: '不動産はレバレッジと家賃収入を活用できる一方、流動性や空室リスクの理解が必須だからです。', summary: ['家賃収入(インカム)と値上がり(キャピタル)', 'ローンでレバレッジをかけられる', '流動性・空室・修繕リスクに注意'], detail: '実物不動産は借入を使って自己資金以上の投資ができ、インフレにも比較的強い資産です。一方で売買に時間がかかり、空室・修繕・金利上昇のリスクがあります。少額から始めるならREITも選択肢です。' }
};


/* ==================== 7. CHART RENDERER (Canvas) ==================== */

function setupCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    const ctx = canvas.getContext('2d');
    const parent = canvas.parentElement;
    if (!parent) return null;
    const rect = parent.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.scale(dpr, dpr);
    return { ctx, width: rect.width, height: rect.height };
}

function renderCanvasSafely(canvasId, drawFn) {
    requestAnimationFrame(() => {
        const setup = setupCanvas(canvasId);
        if (!setup) {
            requestAnimationFrame(() => {
                const retry = setupCanvas(canvasId);
                if (retry) drawFn(retry);
            });
            return;
        }
        drawFn(setup);
    });
}

function drawDonutChart(canvasId, data, colors) {
    renderCanvasSafely(canvasId, ({ ctx, width, height }) => {
        const cx = width / 2, cy = height / 2;
        const radius = Math.min(cx, cy) * 0.82;
        const inner = radius * 0.6;
        const total = data.reduce((a, b) => a + b, 0);
        ctx.clearRect(0, 0, width, height);
        if (total === 0) return;
        let start = -Math.PI / 2;
        data.forEach((val, i) => {
            const slice = (val / total) * 2 * Math.PI;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.arc(cx, cy, radius, start, start + slice);
            ctx.closePath();
            ctx.fillStyle = colors[i % colors.length];
            ctx.fill();
            start += slice;
        });
        ctx.beginPath();
        ctx.arc(cx, cy, inner, 0, 2 * Math.PI);
        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--panel-bg') || 'hsl(222,28%,14%)';
        ctx.fill();
    });
}

function drawLineChart(canvasId, labels, datasets, yFmt = formatCompact) {
    renderCanvasSafely(canvasId, ({ ctx, width, height }) => {
        ctx.clearRect(0, 0, width, height);
        const pad = { top: 20, right: 16, bottom: 28, left: 56 };
        const cw = width - pad.left - pad.right;
        const ch = height - pad.top - pad.bottom;
        if (cw <= 0 || ch <= 0 || !labels || !labels.length) return;

        let min = 0, max = 0;
        datasets.forEach(ds => ds.data.forEach(v => { if (v > max) max = v; if (v < min) min = v; }));
        if (max === min) max = min + 10;

        const gridColor = 'hsla(0,0%,100%,0.08)';
        const axisText = 'hsla(222,20%,72%,1)';
        ctx.strokeStyle = gridColor;
        ctx.fillStyle = axisText;
        ctx.font = '10px Inter, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        const steps = 5;
        for (let i = 0; i <= steps; i++) {
            const yVal = min + (max - min) * (i / steps);
            const y = height - pad.bottom - (i / steps) * ch;
            ctx.beginPath();
            ctx.moveTo(pad.left, y);
            ctx.lineTo(width - pad.right, y);
            ctx.stroke();
            ctx.fillText(yFmt(yVal), pad.left - 6, y);
        }
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const xStep = Math.max(1, Math.floor(labels.length / 8));
        for (let i = 0; i < labels.length; i += xStep) {
            const x = pad.left + (i / (labels.length - 1 || 1)) * cw;
            ctx.fillText(labels[i], x, height - pad.bottom + 6);
        }

        const p75 = datasets.find(d => d.id === 'p75');
        const p25 = datasets.find(d => d.id === 'p25');
        if (p75 && p25) {
            ctx.beginPath();
            for (let i = 0; i < labels.length; i++) {
                const x = pad.left + (i / (labels.length - 1 || 1)) * cw;
                const y = height - pad.bottom - ((p75.data[i] - min) / (max - min)) * ch;
                i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
            }
            for (let i = labels.length - 1; i >= 0; i--) {
                const x = pad.left + (i / (labels.length - 1 || 1)) * cw;
                const y = height - pad.bottom - ((p25.data[i] - min) / (max - min)) * ch;
                ctx.lineTo(x, y);
            }
            ctx.fillStyle = 'hsla(190,95%,55%,0.12)';
            ctx.fill();
        }

        datasets.forEach(ds => {
            if (ds.hideLine) return;
            ctx.beginPath();
            ctx.strokeStyle = ds.borderColor || '#fff';
            ctx.lineWidth = ds.borderWidth || 2;
            ctx.setLineDash(ds.dashed ? [5, 5] : []);
            for (let i = 0; i < labels.length; i++) {
                const x = pad.left + (i / (labels.length - 1 || 1)) * cw;
                const y = height - pad.bottom - ((ds.data[i] - min) / (max - min)) * ch;
                i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
            }
            ctx.stroke();
        });
        ctx.setLineDash([]);
    });
}

function drawBarChart(canvasId, labels, data, color) {
    renderCanvasSafely(canvasId, ({ ctx, width, height }) => {
        ctx.clearRect(0, 0, width, height);
        const pad = { top: 20, right: 16, bottom: 28, left: 56 };
        const cw = width - pad.left - pad.right;
        const ch = height - pad.top - pad.bottom;
        if (cw <= 0 || ch <= 0 || !labels || !labels.length) return;
        let max = Math.max(...data) * 1.1;
        if (max === 0) max = 1;
        ctx.strokeStyle = 'hsla(0,0%,100%,0.08)';
        ctx.beginPath();
        ctx.moveTo(pad.left, height - pad.bottom);
        ctx.lineTo(width - pad.right, height - pad.bottom);
        ctx.stroke();
        ctx.fillStyle = 'hsla(222,20%,72%,1)';
        ctx.font = '10px Inter, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        for (let i = 0; i <= 4; i++) {
            const yVal = max * (i / 4);
            const y = height - pad.bottom - (i / 4) * ch;
            ctx.fillText(formatCompact(yVal), pad.left - 6, y);
        }
        const bw = (cw / labels.length) * 0.7;
        const gap = (cw / labels.length) * 0.3;
        ctx.fillStyle = color || 'hsl(190,95%,55%)';
        for (let i = 0; i < labels.length; i++) {
            const x = pad.left + i * (bw + gap) + gap / 2;
            const bh = (data[i] / max) * ch;
            ctx.fillStyle = color || 'hsl(190,95%,55%)';
            ctx.fillRect(x, height - pad.bottom - bh, bw, bh);
            if (i % Math.max(1, Math.floor(labels.length / 8)) === 0 || i === labels.length - 1) {
                ctx.fillStyle = 'hsla(222,20%,72%,1)';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'top';
                ctx.fillText(labels[i], x + bw / 2, height - pad.bottom + 5);
            }
        }
    });
}

function drawScatter(canvasId, points, highlight) {
    renderCanvasSafely(canvasId, ({ ctx, width, height }) => {
        ctx.clearRect(0, 0, width, height);
        const pad = { top: 16, right: 16, bottom: 34, left: 48 };
        const cw = width - pad.left - pad.right;
        const ch = height - pad.top - pad.bottom;
        if (cw <= 0 || ch <= 0 || !points.length) return;
        const xs = points.map(p => p.vol), ys = points.map(p => p.ret);
        const xmin = Math.min(...xs), xmax = Math.max(...xs);
        const ymin = Math.min(...ys), ymax = Math.max(...ys);
        const sx = v => pad.left + ((v - xmin) / (xmax - xmin || 1)) * cw;
        const sy = v => height - pad.bottom - ((v - ymin) / (ymax - ymin || 1)) * ch;

        ctx.strokeStyle = 'hsla(0,0%,100%,0.08)';
        ctx.fillStyle = 'hsla(222,20%,72%,1)';
        ctx.font = '10px Inter, sans-serif';
        ctx.beginPath();
        ctx.moveTo(pad.left, pad.top);
        ctx.lineTo(pad.left, height - pad.bottom);
        ctx.lineTo(width - pad.right, height - pad.bottom);
        ctx.stroke();
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText('リスク(変動) →', width / 2, height - 14);
        ctx.save();
        ctx.translate(12, height / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('← リターン', 0, 0);
        ctx.restore();

        ctx.fillStyle = 'hsla(190,95%,55%,0.35)';
        points.forEach(p => {
            ctx.beginPath();
            ctx.arc(sx(p.vol), sy(p.ret), 2.4, 0, 2 * Math.PI);
            ctx.fill();
        });
        if (highlight) {
            ctx.fillStyle = 'hsl(30,90%,60%)';
            ctx.beginPath();
            ctx.arc(sx(highlight.vol), sy(highlight.ret), 6, 0, 2 * Math.PI);
            ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.textAlign = 'left';
            ctx.fillText('あなたの配分', sx(highlight.vol) + 8, sy(highlight.ret) - 6);
        }
    });
}


/* ==================== 8. UI COMPONENTS ==================== */

function showToast(message, type = 'info', duration = 3000) {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const icons = { info: 'ℹ️', success: '✅', warning: '⚠️', error: '❌' };
    const toast = document.createElement('div');
    toast.className = `toast-item toast-${type} glass-panel`;
    toast.setAttribute('role', 'alert');
    toast.innerHTML = `<span class="toast-icon" aria-hidden="true">${icons[type] || 'ℹ️'}</span><span class="toast-message">${escapeHTML(message)}</span>`;
    container.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add('toast-visible'));
    setTimeout(() => {
        toast.classList.remove('toast-visible');
        setTimeout(() => toast.remove(), 300);
    }, duration);
}

function showUndoToast(message, actionLabel, actionFn, duration = 6000) {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = 'toast-item toast-info glass-panel';
    toast.setAttribute('role', 'alert');
    const btn = document.createElement('button');
    btn.className = 'btn btn-sm btn-outline toast-action';
    btn.textContent = actionLabel;
    toast.innerHTML = `<span class="toast-icon" aria-hidden="true">↩️</span><span class="toast-message">${escapeHTML(message)}</span>`;
    toast.appendChild(btn);
    btn.addEventListener('click', () => { actionFn(); toast.remove(); });
    container.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add('toast-visible'));
    setTimeout(() => {
        toast.classList.remove('toast-visible');
        setTimeout(() => toast.remove(), 300);
    }, duration);
}

let modalKeydownHandler = null;
function openModal(innerHTML) {
    const modal = document.getElementById('modal-container');
    const body = document.getElementById('modal-body');
    if (!modal || !body) return;
    body.innerHTML = innerHTML;
    modal.classList.remove('hidden');
    modal.setAttribute('aria-hidden', 'false');
    const focusable = body.querySelector('input, select, textarea, button');
    if (focusable) setTimeout(() => focusable.focus(), 30);
    modalKeydownHandler = (e) => { if (e.key === 'Escape') closeModal(); };
    document.addEventListener('keydown', modalKeydownHandler);
}

function closeModal() {
    const modal = document.getElementById('modal-container');
    if (modal) {
        modal.classList.add('hidden');
        modal.setAttribute('aria-hidden', 'true');
    }
    if (modalKeydownHandler) { document.removeEventListener('keydown', modalKeydownHandler); modalKeydownHandler = null; }
}

// 汎用モーダルフォーム: prompt() を全廃する中核。
// fields: [{ key, label, type:'text'|'number'|'select', options:[{value,label}], unit:'man', value, min, placeholder, required, help }]
function openModalForm({ title, fields, submitLabel = '保存', onSubmit }) {
    const fieldHtml = fields.map(f => {
        const id = 'mf_' + f.key;
        if (f.type === 'select') {
            const opts = (f.options || []).map(o => `<option value="${escapeHTML(o.value)}" ${String(o.value) === String(f.value) ? 'selected' : ''}>${escapeHTML(o.label)}</option>`).join('');
            return `<div class="input-group mb-3">
                <label for="${id}">${escapeHTML(f.label)}</label>
                <select id="${id}" data-key="${escapeHTML(f.key)}">${opts}</select>
                <div class="field-error" id="${id}_err"></div>
            </div>`;
        }
        const unitAttr = f.unit === 'man' ? 'data-unit="man"' : '';
        const previewHtml = f.unit === 'man' ? `<div class="unit-preview" id="${id}_prev"></div>` : '';
        return `<div class="input-group mb-3">
            <label for="${id}">${escapeHTML(f.label)}${f.unit === 'man' ? '（万円）' : ''}</label>
            <input type="${f.type === 'number' ? 'number' : 'text'}" id="${id}" data-key="${escapeHTML(f.key)}" ${unitAttr}
                value="${f.value !== undefined && f.value !== null ? escapeHTML(f.value) : ''}"
                placeholder="${escapeHTML(f.placeholder || '')}" ${f.min !== undefined ? `min="${f.min}"` : ''} ${f.type === 'number' ? 'step="1"' : ''}>
            ${previewHtml}
            ${f.help ? `<p class="text-xs text-muted mt-1">${escapeHTML(f.help)}</p>` : ''}
            <div class="field-error" id="${id}_err"></div>
        </div>`;
    }).join('');

    openModal(`
        <h2 class="mb-4 text-cyan">${escapeHTML(title)}</h2>
        <form id="modal-form" novalidate>
            ${fieldHtml}
            <div class="flex-row gap-2 justify-end mt-4">
                <button type="button" class="btn btn-outline" id="modal-form-cancel">キャンセル</button>
                <button type="submit" class="btn btn-primary">${escapeHTML(submitLabel)}</button>
            </div>
        </form>
    `);

    const form = document.getElementById('modal-form');
    if (!form) return;
    // 単位プレビュー
    form.querySelectorAll('input[data-unit="man"]').forEach(inp => {
        const prev = document.getElementById(inp.id + '_prev');
        const upd = () => { if (prev) prev.textContent = inp.value !== '' && !isNaN(parseFloat(inp.value)) ? '= ' + formatJPY(parseFloat(inp.value)) : ''; };
        inp.addEventListener('input', upd);
        upd();
    });
    document.getElementById('modal-form-cancel')?.addEventListener('click', closeModal);
    form.addEventListener('submit', (e) => {
        e.preventDefault();
        const values = {};
        let ok = true;
        fields.forEach(f => {
            const el = document.getElementById('mf_' + f.key);
            const errEl = document.getElementById('mf_' + f.key + '_err');
            if (errEl) errEl.textContent = '';
            if (el) el.classList.remove('input-error');
            let v = el ? el.value : '';
            if (f.type === 'number') {
                const num = parseFloat(v);
                if (f.required && (v === '' || isNaN(num))) { ok = false; setFieldError(f.key, '数値を入力してください。'); return; }
                if (!isNaN(num) && f.min !== undefined && num < f.min) { ok = false; setFieldError(f.key, `${f.min} 以上で入力してください。`); return; }
                v = isNaN(num) ? 0 : num;
            } else if (f.type === 'text') {
                if (f.required && !String(v).trim()) { ok = false; setFieldError(f.key, '入力してください。'); return; }
            }
            values[f.key] = v;
        });
        if (!ok) return;
        closeModal();
        onSubmit(values);
    });
}

function setFieldError(key, msg) {
    const el = document.getElementById('mf_' + key);
    const errEl = document.getElementById('mf_' + key + '_err');
    if (el) el.classList.add('input-error');
    if (errEl) errEl.textContent = msg;
}

function openConfirm({ title, message, confirmLabel = 'OK', danger = false, onConfirm }) {
    openModal(`
        <h2 class="mb-3 ${danger ? 'text-red' : 'text-cyan'}">${escapeHTML(title)}</h2>
        <p class="text-sm text-muted mb-4 leading-relaxed">${escapeHTML(message)}</p>
        <div class="flex-row gap-2 justify-end">
            <button type="button" class="btn btn-outline" id="confirm-cancel">キャンセル</button>
            <button type="button" class="btn ${danger ? 'btn-danger' : 'btn-primary'}" id="confirm-ok">${escapeHTML(confirmLabel)}</button>
        </div>
    `);
    document.getElementById('confirm-cancel')?.addEventListener('click', closeModal);
    document.getElementById('confirm-ok')?.addEventListener('click', () => { closeModal(); onConfirm(); });
}

// 用語ヘルプ(CSS ポップオーバー)。初心者/プロ問わず利用可能。
function termTip(term, displayText) {
    const def = GLOSSARY[term] || '';
    const label = displayText || term;
    return `<span class="term" tabindex="0" role="note" aria-label="${escapeHTML(term)}の説明: ${escapeHTML(def)}">${escapeHTML(label)}<span class="term-badge" aria-hidden="true">?</span><span class="term-pop">${escapeHTML(def)}</span></span>`;
}

function updateUIMode(mode) {
    appState.uiMode = mode === 'pro' ? 'pro' : 'beginner';
    saveState();
    const bR = document.getElementById('mode-beginner-radio');
    const pR = document.getElementById('mode-pro-radio');
    if (bR) bR.checked = appState.uiMode === 'beginner';
    if (pR) pR.checked = appState.uiMode === 'pro';
    document.querySelectorAll('.mode-beginner').forEach(el => el.classList.toggle('hidden', appState.uiMode !== 'beginner'));
    document.querySelectorAll('.mode-pro').forEach(el => el.classList.toggle('hidden', appState.uiMode !== 'pro'));
    document.querySelectorAll('.mode-btn').forEach(btn => {
        const isPro = btn.getAttribute('for') === 'mode-pro-radio';
        btn.classList.toggle('active', (isPro && appState.uiMode === 'pro') || (!isPro && appState.uiMode === 'beginner'));
    });
    renderRecommendations();
}

// 金額入力の換算プレビュー(グローバル委譲)
function bindUnitPreviews(root = document) {
    root.querySelectorAll('input[data-unit="man"]').forEach(inp => {
        if (inp._unitBound) return;
        inp._unitBound = true;
        const prevId = inp.getAttribute('data-preview');
        const update = () => {
            const target = prevId ? document.getElementById(prevId) : inp.parentElement.querySelector('.unit-preview');
            if (target) target.textContent = (inp.value !== '' && !isNaN(parseFloat(inp.value))) ? '= ' + formatJPY(parseFloat(inp.value)) : '';
        };
        inp.addEventListener('input', update);
        update();
    });
}


/* ==================== 9. SECTION RENDERERS ==================== */

function renderDashboard() {
    const monthlyIncome = getMonthlyIncome();
    const saving = monthlyIncome - appState.expenses;
    const savingsRate = monthlyIncome > 0 ? (saving / monthlyIncome) * 100 : 0;
    const total = getTotalAssets();

    const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
    set('kpi-total-assets', formatJPY(total));
    set('kpi-savings-rate', Math.max(0, savingsRate).toFixed(1) + '%');
    set('kpi-target-savings', getStageInfo().targetSaving + '%');

    // 前月比
    const delta = getAssetsDeltaPct();
    const deltaEl = document.getElementById('kpi-assets-delta');
    if (deltaEl) {
        if (delta === null) { deltaEl.textContent = '—'; deltaEl.className = 'text-muted'; }
        else { deltaEl.textContent = (delta >= 0 ? '+' : '') + delta.toFixed(1) + '%'; deltaEl.className = delta >= 0 ? 'text-green' : 'text-red'; }
    }

    // FIRE
    const fire = getFireTarget();
    const fireProgress = fire > 0 ? Math.min(100, Math.max(0, (total / fire) * 100)) : 0;
    set('kpi-fire-progress', fireProgress.toFixed(1) + '%');
    set('kpi-fire-remaining', formatJPY(Math.max(0, fire - total)));

    // リスク
    const port = portfolioStats(getModelPortfolio(appState.riskTolerance.level), appState.assumptions.riskFree);
    set('kpi-risk-level', RISK_LABEL[appState.riskTolerance.level] || 'バランス型');
    set('kpi-volatility', (port.vol * 100).toFixed(1) + '%');

    // インフレ警告(現金ベース)
    const emergency = getEmergencyFund();
    const banner = document.getElementById('inflation-alert');
    if (banner) {
        const overCash = appState.cash > emergency * 1.5 && appState.cash > 0;
        banner.classList.toggle('hidden', !overCash);
        if (overCash) {
            const msgEl = document.getElementById('inflation-alert-msg');
            if (msgEl) {
                const infl = (appState.assumptions.inflation * 100).toFixed(1);
                msgEl.textContent = `現金 ${formatJPY(appState.cash)} は生活防衛資金の目安(${formatJPY(emergency)})を大きく上回っています。想定インフレ率 ${infl}% では現金の実質価値が年々目減りするため、一部を分散投資に回すことを検討しましょう。`;
            }
        }
    }

    // Next Best Action
    generateActionItems();
    const nba = document.getElementById('next-best-action');
    if (nba) {
        const pending = appState.actionItems.find(a => !a.completed);
        if (pending) {
            nba.classList.remove('hidden');
            nba.innerHTML = `
                <div class="nba-icon" aria-hidden="true">🎯</div>
                <div class="nba-body">
                    <div class="nba-label">次にやること</div>
                    <div class="nba-title">${escapeHTML(pending.title)}</div>
                    <div class="nba-why">${escapeHTML(pending.why)}</div>
                </div>
                <div class="nba-actions">
                    <button class="btn btn-sm btn-primary" onclick="toggleAction('${escapeHTML(pending.id)}', true)">完了にする</button>
                    <button class="btn btn-sm btn-outline" onclick="app.navigateTo('action')">一覧</button>
                </div>`;
        } else {
            nba.classList.add('hidden');
        }
    }

    // 収支ドーナツ
    const incColors = ['hsl(190,95%,55%)', 'hsl(265,85%,65%)', 'hsl(145,70%,55%)', 'hsl(30,90%,60%)', 'hsl(0,0%,70%)', 'hsl(45,90%,55%)', 'hsl(320,75%,60%)'];
    const incData = [], incLabels = [];
    const typeNames = { salary: '給与', side: '副業', pension: '年金', realestate: '不動産', other: 'その他' };
    (appState.incomes || []).forEach(inc => {
        const amt = parseFloat(inc.amount) || 0;
        if (amt > 0) { incData.push(amt); incLabels.push(typeNames[inc.type] || inc.type); }
    });
    (appState.hourlyIncomes || []).forEach((inc, i) => {
        const amt = ((parseFloat(inc.hourly) || 0) * (parseFloat(inc.shifts) || 0) * (parseFloat(inc.hoursPerShift) || 0) * 4.33) / 10000;
        if (amt > 0) { incData.push(amt); incLabels.push(inc.jobName || `時給制${i + 1}`); }
    });
    incData.push(appState.expenses); incLabels.push('生活費(支出)');
    drawDonutChart('incomeDonutChart', incData.length ? incData : [1], incColors);
    const legend = document.getElementById('incomeDonutLegend');
    if (legend) {
        legend.innerHTML = incLabels.map((l, i) => `<div class="legend-item"><span class="legend-color" style="background:${incColors[i % incColors.length]}"></span>${escapeHTML(l)}: ${formatJPY(incData[i])}/月</div>`).join('');
    }

    // クイックアクション
    const quick = document.getElementById('dashboard-quick-actions');
    if (quick) {
        const pending = appState.actionItems.filter(a => !a.completed).slice(0, 3);
        quick.innerHTML = pending.length
            ? pending.map(a => `<div class="quick-action-item"><input type="checkbox" id="dash-a-${escapeHTML(a.id)}" onchange="toggleAction('${escapeHTML(a.id)}', this.checked)"><label for="dash-a-${escapeHTML(a.id)}">${escapeHTML(a.title)}</label></div>`).join('')
            : '<p class="text-muted text-sm">急ぎのアクションはありません。よくできています！</p>';
    }

    // 目標ダイジェスト
    const goals = document.getElementById('dashboard-goals-digest');
    if (goals) {
        if ((appState.goals || []).length) {
            const gn = { fire: 'FIRE達成', education: '教育費', house: '住宅購入', retirement: '老後資金', defense: '資産防衛', custom: 'カスタム目標' };
            goals.innerHTML = appState.goals.map(g => {
                const prog = g.targetAmount > 0 ? Math.min(100, Math.max(0, (total / g.targetAmount) * 100)) : 0;
                return `<div class="goal-digest-item mb-2"><div class="flex-row justify-space-between mb-1"><span>${escapeHTML(gn[g.type] || g.title || g.type)}</span><span class="text-cyan">${prog.toFixed(1)}%</span></div><div class="progress-bar"><div class="progress-fill highlight-bg-cyan" style="width:${prog}%"></div></div></div>`;
            }).join('');
        } else {
            goals.innerHTML = '<p class="text-muted text-sm">目標が未設定です。「目標管理」から追加しましょう。</p>';
        }
    }

    renderContributionCard();
}

/* ---- Simulator ---- */
function renderSimulatorTab(tabId = null) {
    if (!tabId) tabId = document.querySelector('.tab-btn.active')?.getAttribute('data-tab') || 'mc';
    if (tabId === 'mc') runMonteCarloSim();
    if (tabId === 'compound') runCompoundSim();
    if (tabId === 'withdrawal') runWithdrawalSim();
    bindSimInputs();
}

let simBound = false;
function bindSimInputs() {
    if (simBound) return;
    simBound = true;
    const binds = [
        { id: 'mc-years', valId: 'mc-years-val', suffix: '年' },
        { id: 'cmp-monthly', valId: 'cmp-monthly-val', suffix: '万円' },
        { id: 'cmp-rate', valId: 'cmp-rate-val', suffix: '%' },
        { id: 'cmp-years', valId: 'cmp-years-val', suffix: '年' },
        { id: 'wd-rate', valId: 'wd-rate-val', suffix: '%' },
        { id: 'wd-inflation', valId: 'wd-inflation-val', suffix: '%' },
        { id: 'wd-return', valId: 'wd-return-val', suffix: '%' }
    ];
    binds.forEach(b => {
        const el = document.getElementById(b.id);
        if (el) {
            el.addEventListener('input', (e) => { const t = document.getElementById(b.valId); if (t) t.textContent = e.target.value + b.suffix; });
            el.addEventListener('change', () => { if (b.id.startsWith('cmp')) runCompoundSim(); if (b.id.startsWith('wd')) runWithdrawalSim(); });
        }
    });
    document.getElementById('btn-run-mc')?.addEventListener('click', runMonteCarloSim);
}

function runMonteCarloSim() {
    const initial = parseFloat(document.getElementById('mc-initial')?.value) || 100;
    const monthly = parseFloat(document.getElementById('mc-monthly')?.value) || 5;
    const years = parseInt(document.getElementById('mc-years')?.value) || 30;
    const mu = (parseFloat(document.getElementById('mc-return')?.value) || 5) / 100;
    const sigma = (parseFloat(document.getElementById('mc-volatility')?.value) || 12) / 100;
    const res = runMonteCarlo(initial, monthly, years, mu, sigma, 1000);
    const last = years;
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = formatJPY(v); };
    set('mc-res-median', res.p50[last]);
    set('mc-res-top', res.p75[last]);
    set('mc-res-worst', res.p5[last]);
    drawLineChart('mcChart', res.labels, [
        { id: 'p75', data: res.p75, hideLine: true },
        { id: 'p25', data: res.p25, hideLine: true },
        { id: 'median', data: res.p50, borderColor: 'hsl(190,95%,55%)', borderWidth: 2.5 },
        { id: 'best', data: res.p95, borderColor: 'hsl(145,70%,55%)', borderWidth: 1, dashed: true },
        { id: 'worst', data: res.p5, borderColor: 'hsl(0,75%,60%)', borderWidth: 1, dashed: true }
    ]);
}

function runCompoundSim() {
    const monthly = parseFloat(document.getElementById('cmp-monthly')?.value) || 5;
    const rate = (parseFloat(document.getElementById('cmp-rate')?.value) || 5) / 100;
    const years = parseInt(document.getElementById('cmp-years')?.value) || 20;
    let total = 0, principal = 0;
    const data = [0], labels = ['0年'];
    for (let y = 1; y <= years; y++) {
        for (let m = 0; m < 12; m++) total = (total + monthly) * (1 + rate / 12);
        principal += monthly * 12;
        data.push(total);
        labels.push(`${y}年`);
    }
    const resEl = document.getElementById('cmp-total-result');
    if (resEl) resEl.textContent = formatJPY(total);
    const prinEl = document.getElementById('cmp-principal');
    if (prinEl) prinEl.textContent = `元本 ${formatJPY(principal)} / 運用益 ${formatJPY(total - principal)}`;
    drawBarChart('cmpChart', labels, data, 'hsl(265,85%,65%)');
}

function runWithdrawalSim() {
    const initial = parseFloat(document.getElementById('wd-initial')?.value) || 3000;
    const rate = (parseFloat(document.getElementById('wd-rate')?.value) || 4) / 100;
    const inf = (parseFloat(document.getElementById('wd-inflation')?.value) || 2) / 100;
    const ret = (parseFloat(document.getElementById('wd-return')?.value) || 3) / 100;
    let balance = initial, wd = initial * rate;
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set('wd-first-year', `${formatJPY(wd)}/年`);
    set('wd-monthly', `(月 ${formatJPY(wd / 12)})`);
    const data = [balance], labels = ['0年'];
    let lasted = 0;
    for (let y = 1; y <= 50; y++) {
        balance = balance * (1 + ret) - wd;
        wd = wd * (1 + inf);
        if (balance < 0) balance = 0;
        data.push(balance);
        labels.push(`${y}年`);
        if (balance > 0) lasted = y; else break;
    }
    const lon = document.getElementById('wd-longevity');
    if (lon) {
        if (lasted >= 50) { lon.textContent = '50年以上'; lon.className = 'text-green'; }
        else { lon.textContent = `${lasted}年`; lon.className = lasted > 25 ? 'text-orange' : 'text-red'; }
    }
    drawLineChart('wdChart', labels, [{ id: 'balance', data, borderColor: 'hsl(30,90%,60%)', borderWidth: 2 }]);
}

/* ---- Goals (モーダルフォーム, prompt廃止) ---- */
const GOAL_TYPES = [
    { value: 'fire', label: '🏖️ FIRE達成' }, { value: 'education', label: '🎓 教育費' },
    { value: 'house', label: '🏠 住宅購入' }, { value: 'retirement', label: '🌅 老後資金' },
    { value: 'defense', label: '🛡️ 資産防衛' }, { value: 'custom', label: '🎯 その他' }
];
const GOAL_NAMES = { fire: 'FIRE達成', education: '教育費', house: '住宅購入', retirement: '老後資金', defense: '資産防衛', custom: 'カスタム目標' };
const GOAL_ICONS = { fire: '🏖️', education: '🎓', house: '🏠', retirement: '🌅', defense: '🛡️', custom: '🎯' };

function openGoalForm() {
    const suggestedFire = Math.round(getFireTarget());
    openModalForm({
        title: '新しい目標を追加',
        submitLabel: '追加',
        fields: [
            { key: 'type', label: '目標の種類', type: 'select', options: GOAL_TYPES, value: 'fire' },
            { key: 'targetAmount', label: '目標金額', type: 'number', unit: 'man', value: suggestedFire, min: 1, required: true, help: `FIREの目安は年間支出の25倍 = 約 ${formatJPY(suggestedFire)}` },
            { key: 'targetAge', label: '達成したい年齢', type: 'number', value: appState.profile.age + 10, min: appState.profile.age + 1, required: true }
        ],
        onSubmit: (v) => {
            appState.goals.push({ id: uid('goal'), type: v.type, targetAmount: v.targetAmount, targetAge: v.targetAge });
            saveState();
            renderGoals();
            showToast('目標を追加しました。', 'success');
        }
    });
}

function renderGoals() {
    const c = document.getElementById('goals-grid-container');
    if (!c) return;
    const total = getTotalAssets();
    if (!(appState.goals || []).length) {
        c.innerHTML = `<div class="empty-state glass-panel"><div class="empty-icon" aria-hidden="true">🎯</div><p>まだ目標がありません。</p><button class="btn btn-primary mt-3" onclick="openGoalForm()">＋ 最初の目標を追加</button></div>`;
        return;
    }
    c.innerHTML = appState.goals.map(g => {
        const prog = g.targetAmount > 0 ? Math.min(100, Math.max(0, (total / g.targetAmount) * 100)) : 0;
        const rem = Math.max(0, g.targetAge - appState.profile.age);
        return `<div class="goal-card glass-panel">
            <div class="goal-icon" aria-hidden="true">${GOAL_ICONS[g.type] || '🎯'}</div>
            <div class="goal-name font-bold text-cyan mb-1">${escapeHTML(GOAL_NAMES[g.type] || g.title || g.type)}</div>
            <div class="goal-target text-xl font-bold mb-2">${formatJPY(g.targetAmount)}</div>
            <div class="text-xs text-muted mb-2 flex-row justify-space-between"><span>目標: ${escapeHTML(g.targetAge)}歳</span><span>あと ${escapeHTML(rem)}年</span></div>
            <div class="progress-bar mb-2"><div class="progress-fill highlight-bg-cyan" style="width:${prog}%"></div></div>
            <div class="text-right text-sm text-cyan mb-2">${prog.toFixed(1)}% 達成</div>
            <button class="btn btn-outline btn-sm full-width" onclick="removeGoal('${escapeHTML(g.id)}')">削除</button>
        </div>`;
    }).join('');
}

G.removeGoal = function (id) {
    const i = appState.goals.findIndex(g => g.id === id);
    if (i >= 0) { appState.goals.splice(i, 1); saveState(); renderGoals(); showToast('目標を削除しました。', 'info'); }
};
G.openGoalForm = openGoalForm;

/* ---- Recommendations ---- */
const productCatalog = [
    { name: 'eMAXIS Slim 全世界株式(オルカン)', cat: '株式', fee: '0.05775%', alloc: '40%', desc: '全世界の株式に1本で分散投資できる定番の低コストファンド。' },
    { name: 'eMAXIS Slim 米国株式(S&P500)', cat: '株式', fee: '0.09372%', alloc: '20%', desc: '米国の主要500社に連動する成長期待のファンド。' },
    { name: 'eMAXIS Slim 先進国債券', cat: '債券', fee: '0.154%', alloc: '15%', desc: 'リスクを抑え安定した利回りを狙う債券ファンド。' },
    { name: 'ニッセイ外国株式インデックス', cat: '株式', fee: '0.09889%', alloc: '15%', desc: '日本を除く先進国株式に低コストで投資。' },
    { name: 'eMAXIS Slim 国内債券', cat: '債券', fee: '0.132%', alloc: '10%', desc: '値動きが小さく、ポートフォリオの安定装置。' }
];

function renderRecommendations() {
    const level = appState.riskTolerance.level;
    const profileEl = document.getElementById('rec-risk-profile');
    if (profileEl) profileEl.textContent = RISK_LABEL[level] || 'バランス型';

    const weights = getModelPortfolio(level);
    const port = portfolioStats(weights, appState.assumptions.riskFree);
    const labels = Object.keys(weights);
    const data = Object.values(weights).map(v => v * 100);
    const colors = ['#00B4D8', '#9D4EDD', '#2EC4B6', '#FF9F1C', '#E71D36', '#FFCA3A', '#8D99AE'];
    drawDonutChart('portfolioDonutChart', data, colors);

    const legend = document.getElementById('portfolio-legend');
    if (legend) {
        legend.innerHTML = labels.map((l, i) => `<div class="port-item"><span class="port-label"><span class="legend-color" style="background:${colors[i % colors.length]}"></span> ${escapeHTML(ASSET_NAMES[l] || l)}</span><span class="port-val">${(weights[l] * 100).toFixed(1)}%</span></div>`).join('');
    }

    // 初心者モード: 星評価＋平易な説明
    const stars = RISK_STARS[level] || 3;
    const beginnerBox = document.getElementById('rec-beginner-detail');
    if (beginnerBox) {
        const expPct = (port.mu * 100).toFixed(1);
        const dropPct = (Math.abs(port.var95) * 100).toFixed(0);
        beginnerBox.innerHTML = `
            <div class="star-rating" aria-label="リスクレベル ${stars}/5">${'★'.repeat(stars)}${'☆'.repeat(5 - stars)}</div>
            <p class="text-sm leading-relaxed mt-2">あなたのタイプは「<strong class="text-cyan">${RISK_LABEL[level]}</strong>」です。世界に分散したこの組み合わせなら、<strong>年 約${expPct}%</strong> の成長が期待できます。ただし相場が悪い年は <strong class="text-orange">1年で最大${dropPct}%ほど下がる</strong>こともあります。長く続けるほど、値動きの荒さは平らになっていきます。</p>
            <p class="text-xs text-muted mt-2">※ 期待値であり将来を保証するものではありません。</p>`;
    }

    // プロモード: 指標＋効率的フロンティア
    const setP = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setP('risk-var', (port.var95 * 100).toFixed(1) + '%');
    setP('risk-sharpe', port.sharpe.toFixed(2));
    setP('risk-return', (port.mu * 100).toFixed(1) + '%');
    setP('risk-vol', (port.vol * 100).toFixed(1) + '%');
    if (appState.uiMode === 'pro') {
        const pts = sampleFrontier(appState.assumptions.riskFree, 500);
        drawScatter('frontierChart', pts, { vol: port.vol, ret: port.mu });
    }

    // 商品リスト
    const prodEl = document.getElementById('products-list');
    if (prodEl) {
        prodEl.innerHTML = productCatalog.map(p => `<div class="product-card glass-panel mb-3 p-4">
            <div class="flex-row justify-space-between align-center mb-2"><span class="font-bold text-cyan">${escapeHTML(p.name)}</span><span class="badge highlight-bg-cyan">${escapeHTML(p.alloc)}</span></div>
            <div class="text-xs text-muted flex-row gap-4 mb-2"><span>カテゴリ: ${escapeHTML(p.cat)}</span><span>${termTip('信託報酬', '信託報酬')}: ${escapeHTML(p.fee)}</span></div>
            <p class="text-sm leading-relaxed">${escapeHTML(p.desc)}</p></div>`).join('');
    }
}

/* ---- Education ---- */
function renderEducation() {
    const tiersEl = document.getElementById('edu-tiers');
    if (tiersEl) {
        tiersEl.innerHTML = eduData.map(tier => `<div class="edu-tier mb-4">
            <div class="edu-tier-header flex-row align-center gap-2 mb-2"><span aria-hidden="true">📘</span><h3>${escapeHTML(tier.tier)}</h3></div>
            <div class="edu-topics grid-cols-2 gap-3">
                ${tier.items.map(it => `<button class="edu-topic-card glass-panel p-3" onclick="showEduModal('${it.id}')"><div class="topic-title font-bold text-cyan">${escapeHTML(it.title)}</div><div class="topic-desc text-xs text-muted">${escapeHTML((EDU_CONTENT[it.id]?.summary[0]) || '')}</div></button>`).join('')}
            </div></div>`).join('');
    }
    renderGlossary(Object.entries(GLOSSARY));
    renderEduRecommended();
    document.getElementById('glossary-search')?.addEventListener('input', (e) => {
        const q = e.target.value.toLowerCase();
        renderGlossary(Object.entries(GLOSSARY).filter(([t, d]) => t.toLowerCase().includes(q) || d.toLowerCase().includes(q)));
    });
}

function renderGlossary(entries) {
    const el = document.getElementById('glossary-list');
    if (el) el.innerHTML = entries.map(([t, d]) => `<div class="glossary-item mb-2 p-2"><div class="font-bold text-purple">${escapeHTML(t)}</div><div class="text-xs text-muted mt-1">${escapeHTML(d)}</div></div>`).join('');
}

const stageEduMap = {
    student: 'e6', new_adult: 'e10', career: 'e9', partner: 'e9', parent: 'e14', senior_career: 'e6', pre_retire: 'e15', retire: 'e13'
};
function renderEduRecommended() {
    const c = document.getElementById('edu-recommended');
    if (!c) return;
    const id = stageEduMap[appState.profile.lifeStage] || 'e9';
    const item = EDU_CONTENT[id];
    const title = eduData.flatMap(t => t.items).find(i => i.id === id)?.title || '';
    c.innerHTML = `<div class="edu-recommended-card glass-panel p-4">
        <p class="text-xs text-muted mb-1">${escapeHTML(getStageInfo().name)}のあなたに</p>
        <h4 class="text-cyan mb-2 font-bold">${escapeHTML(title)}</h4>
        <p class="text-xs text-muted leading-relaxed mb-3">${escapeHTML(item.why)}</p>
        <button class="btn btn-sm btn-outline full-width" onclick="showEduModal('${id}')">詳しく読む</button></div>`;
}

G.showEduModal = function (id) {
    const item = EDU_CONTENT[id];
    const title = eduData.flatMap(t => t.items).find(i => i.id === id)?.title || '';
    if (!item) return;
    openModal(`
        <h2 class="mb-4 text-cyan">${escapeHTML(title)}</h2>
        <div class="mb-4"><span class="badge highlight-bg-purple text-xs">なぜ大切？</span><p class="text-sm text-muted leading-relaxed mt-2">${escapeHTML(item.why)}</p></div>
        <div class="mb-4"><span class="badge highlight-bg-cyan text-xs">3行まとめ</span><ul class="text-sm text-muted mt-2 pl-4 leading-relaxed" style="list-style:disc">${item.summary.map(s => `<li>${escapeHTML(s)}</li>`).join('')}</ul></div>
        <div><span class="badge text-xs" style="background:hsl(145,50%,30%)">くわしく</span><p class="text-sm text-muted leading-relaxed mt-2 border-t pt-3">${escapeHTML(item.detail)}</p></div>
        <div class="flex-row justify-end mt-4"><button class="btn btn-outline" onclick="closeModal()">閉じる</button></div>
    `);
};
G.closeModal = closeModal;

/* ---- Life Plan (実データ連動) ---- */
function openEventForm() {
    const curYear = new Date().getFullYear();
    openModalForm({
        title: 'ライフイベントを追加',
        submitLabel: '追加',
        fields: [
            { key: 'name', label: 'イベント名', type: 'text', value: '', placeholder: '例: 車の購入', required: true },
            { key: 'year', label: '予定年(西暦)', type: 'number', value: curYear + 3, min: curYear, required: true },
            { key: 'cost', label: '費用', type: 'number', unit: 'man', value: 200, min: 0, required: true }
        ],
        onSubmit: (v) => {
            appState.lifeEvents.push({ id: uid('ev'), name: v.name, year: v.year, cost: v.cost });
            saveState();
            renderLifePlan();
            showToast(`「${v.name}」を追加しました。`, 'success');
        }
    });
}
G.openEventForm = openEventForm;

function renderLifePlan() {
    const list = document.getElementById('events-list');
    if (!list) return;
    appState.lifeEvents.sort((a, b) => a.year - b.year);
    if (!appState.lifeEvents.length) {
        list.innerHTML = '<div class="empty-state"><p class="text-muted text-sm">イベントがありません。プリセットまたは「＋追加」から設定してください。</p></div>';
    } else {
        list.innerHTML = appState.lifeEvents.map(ev => `<div class="event-item glass-panel mb-2 p-3 flex-row justify-space-between align-center">
            <div><h4 class="font-bold text-cyan">${escapeHTML(ev.name)}</h4><div class="text-xs text-muted">${escapeHTML(ev.year)}年 (${appState.profile.age + (ev.year - new Date().getFullYear())}歳)</div></div>
            <div class="text-right"><div class="font-bold text-purple">${formatJPY(ev.cost)}</div><button class="btn-expand text-red text-xs mt-1" onclick="removeEvent('${escapeHTML(ev.id)}')">削除</button></div></div>`).join('');
    }

    const curYear = new Date().getFullYear();
    const years = 30;
    const labels = [], data = [];
    let balance = getTotalAssets();
    const annualReturn = portfolioStats(getModelPortfolio(appState.riskTolerance.level), appState.assumptions.riskFree).mu;
    const annualSaving = getMonthlySaving() * 12;
    for (let i = 0; i < years; i++) {
        const yr = curYear + i;
        let cost = 0;
        appState.lifeEvents.forEach(e => { if (e.year === yr) cost += e.cost; });
        balance = balance * (1 + annualReturn) + annualSaving - cost;
        if (balance < 0) balance = 0;
        labels.push(`${yr}`);
        data.push(balance);
    }
    drawLineChart('lifePlanChart', labels, [{ id: 'assets', data, borderColor: '#00B4D8', borderWidth: 2 }]);
}

G.removeEvent = function (id) {
    const i = appState.lifeEvents.findIndex(e => e.id === id);
    if (i >= 0) { appState.lifeEvents.splice(i, 1); saveState(); renderLifePlan(); showToast('イベントを削除しました。', 'info'); }
};

/* ---- Action Plan ---- */
const actionTemplates = {
    all: [
        { id: 'a1', title: '生活防衛資金の確保', why: '万一の失業や病気に備え、心の余裕を持つため。', how: '生活費の3〜6ヶ月分を、すぐ使える普通預金に確保する。' },
        { id: 'a2', title: 'ネット証券の口座開設', why: '手数料が安く、優良な投資信託にアクセスできるため。', how: 'SBI証券または楽天証券で、総合口座とNISA口座を申し込む。' },
        { id: 'a3', title: '新NISAで積立設定', why: '非課税の複利効果を最大限に活かすため。', how: 'シミュレーターで積立額を決め、全世界株式インデックスに毎月積立する。' }
    ],
    new_adult: [{ id: 'na1', title: '先取り貯蓄の仕組み化', why: '意志に頼らず自動で貯まる仕組みを作るため。', how: '給料日翌日に自動振替で積立口座へ資金を移す設定にする。' }],
    career: [{ id: 'c1', title: 'iDeCoの検討', why: '掛金が全額所得控除となり節税できるため。', how: '掛金上限を確認し、手数料の安い金融機関で申し込む。' }],
    parent: [{ id: 'pa1', title: '教育資金の期日設計', why: '大学進学など大型支出に計画的に備えるため。', how: '必要時期から逆算し、近い分は預金・遠い分はNISAで準備する。' }],
    pre_retire: [{ id: 'pr1', title: '債券比率の引き上げ', why: 'リタイア直前の暴落リスク(順序リスク)を抑えるため。', how: '株式比率を段階的に下げ、debt・現金クッションを厚くする。' }]
};

function generateActionItems() {
    if (!Array.isArray(appState.actionItems) || appState.actionItems.length === 0) {
        let pool = [...actionTemplates.all];
        const stage = appState.profile.lifeStage;
        if (actionTemplates[stage]) pool = pool.concat(actionTemplates[stage]);
        appState.actionItems = pool.map(p => ({ ...p, completed: false }));
        saveState();
    }
}

function renderActionPlan() {
    generateActionItems();
    const descEl = document.getElementById('action-stage-desc');
    if (descEl) descEl.textContent = `${getStageInfo().name}のあなたに最適化した具体的なToDoです。`;
    const done = appState.actionItems.filter(a => a.completed).length;
    const total = appState.actionItems.length;
    const prog = total > 0 ? (done / total) * 100 : 0;
    const fill = document.getElementById('action-progress-fill');
    const txt = document.getElementById('action-progress-text');
    if (fill) fill.style.width = `${prog}%`;
    if (txt) txt.textContent = `${done}/${total}`;
    const c = document.getElementById('action-lists-container');
    if (c) {
        c.innerHTML = appState.actionItems.map(a => `<div class="custom-check glass-panel ${a.completed ? 'completed' : ''} mb-3 p-4" id="action-item-${escapeHTML(a.id)}">
            <div class="flex-row gap-3 align-center">
                <input type="checkbox" id="chk-${escapeHTML(a.id)}" ${a.completed ? 'checked' : ''} onchange="toggleAction('${escapeHTML(a.id)}', this.checked)">
                <div class="flex-1">
                    <div class="flex-row justify-space-between align-center"><label for="chk-${escapeHTML(a.id)}" class="font-bold cursor-pointer">${escapeHTML(a.title)}</label><button class="btn-expand text-cyan text-xs" onclick="toggleActionExpand('${escapeHTML(a.id)}')" aria-label="詳細を開閉">▼ 詳細</button></div>
                    <div class="action-item-expanded mt-3 hidden">
                        <div class="mb-2"><strong class="text-xs text-purple">なぜ重要？</strong><p class="text-xs text-muted leading-relaxed">${escapeHTML(a.why)}</p></div>
                        <div><strong class="text-xs text-green">具体的なやり方</strong><p class="text-xs text-muted leading-relaxed">${escapeHTML(a.how)}</p></div>
                    </div>
                </div>
            </div></div>`).join('');
    }
}

G.toggleAction = function (id, checked) {
    const item = appState.actionItems.find(a => a.id === id);
    if (item) {
        item.completed = checked;
        saveState();
        const actionActive = document.getElementById('section-action')?.classList.contains('active-section');
        if (actionActive) renderActionPlan();
        renderDashboard();
        if (checked) showToast('アクションを完了にしました！', 'success');
    }
};
G.toggleActionExpand = function (id) {
    const el = document.getElementById(`action-item-${id}`);
    const exp = el?.querySelector('.action-item-expanded');
    if (exp) exp.classList.toggle('hidden');
};

/* ---- Settings ---- */
function renderSettings() {
    const v = (id, val) => { const el = document.getElementById(id); if (el) el.value = val; };
    v('set-name', appState.profile.name);
    v('set-age', appState.profile.age);
    v('set-lifestage', appState.profile.manualStage);
    v('set-cash', appState.cash);
    v('set-invest', appState.investments);
    v('set-expense', appState.expenses);
    bindUnitPreviews(document.getElementById('section-settings') || document);
}


/* ==================== 10. NAVIGATION & INIT ==================== */

const app = {
    navigateTo(sectionId) {
        if (sectionId === 'simulation') sectionId = 'simulator';
        if (sectionId === 'portfolio' || sectionId === 'risk') sectionId = 'recommendations';
        document.querySelectorAll('.section-content').forEach(el => { el.classList.remove('active-section'); el.classList.add('hidden'); });
        const target = document.getElementById(`section-${sectionId}`);
        if (target) { target.classList.remove('hidden'); target.classList.add('active-section'); }
        document.querySelectorAll('.sidebar-nav .nav-item').forEach(el => el.classList.remove('active'));
        document.querySelector(`.sidebar-nav .nav-item[data-section="${sectionId}"]`)?.classList.add('active');
        document.querySelectorAll('.mobile-nav .mobile-nav-item').forEach(el => el.classList.remove('active'));
        document.querySelector(`.mobile-nav .mobile-nav-item[data-section="${sectionId}"]`)?.classList.add('active');
        const titles = { dashboard: 'ダッシュボード', simulator: 'シミュレーター', goals: '目標管理', recommendations: 'おすすめ投資', plan: '運用プラン', education: '教科書', lifeplan: 'ライフプラン', action: 'アクション', settings: '設定' };
        const titleEl = document.getElementById('header-title');
        if (titleEl) titleEl.textContent = titles[sectionId] || 'LifeWealth Pro';
        document.getElementById('mobile-menu-overlay')?.classList.add('hidden');
        if (sectionId === 'dashboard') renderDashboard();
        if (sectionId === 'simulator') renderSimulatorTab();
        if (sectionId === 'recommendations') renderRecommendations();
        if (sectionId === 'education') renderEducation();
        if (sectionId === 'lifeplan') renderLifePlan();
        if (sectionId === 'action') renderActionPlan();
        if (sectionId === 'goals') renderGoals();
        if (sectionId === 'plan') renderPlanSection();
        if (sectionId === 'settings') renderSettings();
    }
};
G.app = app;

function renderSidebar() {
    const nameEl = document.getElementById('sidebar-name');
    const avatarEl = document.getElementById('sidebar-avatar');
    const stageEl = document.getElementById('sidebar-stage');
    const badgeEl = document.getElementById('header-stage-badge');
    if (nameEl) nameEl.textContent = appState.profile.name;
    if (avatarEl) avatarEl.textContent = (appState.profile.name || 'U').charAt(0).toUpperCase();
    const stage = getStageInfo();
    if (stageEl) stageEl.textContent = `ステージ: ${stage.name}`;
    if (badgeEl) badgeEl.innerHTML = `${escapeHTML(stage.icon)} ${escapeHTML(stage.name)}`;
}

function initApp() {
    if (!appState.onboardingComplete) { initOnboarding(); return; }
    document.getElementById('onboarding-overlay')?.classList.add('hidden');
    document.getElementById('app-container')?.classList.remove('hidden');
    updateLifeStage();
    recordAssetSnapshot();
    bindGlobalEvents();
    renderSidebar();
    updateUIMode(appState.uiMode || 'beginner');
    app.navigateTo('dashboard');
    maybeShowFirstRun();
}

function maybeShowFirstRun() {
    if (appState._firstRunShown) return;
    if (!localStorage.getItem('lifewealth_firstrun_done')) {
        appState._firstRunShown = true;
        openModal(`
            <h2 class="mb-2 text-cyan">ようこそ、${escapeHTML(appState.profile.name)}さん 🎉</h2>
            <p class="text-sm text-muted mb-4 leading-relaxed">まずはこの3つから始めましょう。焦らず1つずつでOKです。</p>
            <ol class="firstrun-steps">
                <li><strong>① 生活防衛資金を確保</strong><br><span class="text-xs text-muted">生活費の3〜6ヶ月分を現金で。</span></li>
                <li><strong>② ネット証券とNISA口座を開設</strong><br><span class="text-xs text-muted">SBI・楽天など。低コストで始められます。</span></li>
                <li><strong>③ シミュレーターで積立プランを描く</strong><br><span class="text-xs text-muted">毎月いくら積み立てるか試算しましょう。</span></li>
            </ol>
            <p class="text-xs text-muted mt-3">🔒 入力データはこのブラウザ内だけに保存され、外部には送信されません。</p>
            <div class="flex-row justify-end mt-4"><button class="btn btn-primary" id="firstrun-ok">はじめる</button></div>
        `);
        document.getElementById('firstrun-ok')?.addEventListener('click', () => {
            localStorage.setItem('lifewealth_firstrun_done', '1');
            closeModal();
            app.navigateTo('action');
        });
    }
}

/* ---- Onboarding ---- */
const onboardingState = { currentStep: 1, totalSteps: 7 };

function initOnboarding() {
    document.getElementById('app-container')?.classList.add('hidden');
    document.getElementById('onboarding-overlay')?.classList.remove('hidden');
    updateOnboardingView();
    bindOnboardingEvents();
}

function updateOnboardingView() {
    const progress = (onboardingState.currentStep / onboardingState.totalSteps) * 100;
    const fill = document.getElementById('ob-progress-fill');
    const num = document.getElementById('ob-step-num');
    if (fill) fill.style.width = `${progress}%`;
    if (num) num.textContent = onboardingState.currentStep;
    for (let i = 1; i <= onboardingState.totalSteps; i++) {
        const el = document.getElementById(`ob-step-${i}`);
        if (el) { el.classList.toggle('hidden', i !== onboardingState.currentStep); el.classList.toggle('active', i === onboardingState.currentStep); }
    }
    const prev = document.getElementById('btn-ob-prev');
    const next = document.getElementById('btn-ob-next');
    const finish = document.getElementById('btn-ob-finish');
    if (prev) prev.disabled = onboardingState.currentStep === 1;
    const isLast = onboardingState.currentStep === onboardingState.totalSteps;
    if (next) next.classList.toggle('hidden', isLast);
    if (finish) finish.classList.toggle('hidden', !isLast);
    if (onboardingState.currentStep === 2) {
        const age = parseInt(document.getElementById('ob-age')?.value) || 30;
        appState.profile.age = age;
        const override = document.getElementById('ob-stage-override')?.value || 'auto';
        const stage = lifeStages[determineLifeStage(age, override)];
        const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        set('ob-stage-icon', stage.icon); set('ob-stage-name', stage.name); set('ob-stage-desc', stage.desc);
    }
    bindUnitPreviews(document.getElementById('onboarding-overlay') || document);
}

function updateLiveIncome() {
    const incomes = [];
    document.querySelectorAll('#ob-income-list .income-entry').forEach(entry => {
        const type = entry.querySelector('.ob-inc-type')?.value || 'salary';
        const amount = parseFloat(entry.querySelector('.ob-inc-amount')?.value) || 0;
        if (amount > 0) incomes.push({ type, amount });
    });
    const hourly = [];
    document.querySelectorAll('#ob-hourly-list .hourly-entry').forEach(entry => {
        hourly.push({
            hourly: parseFloat(entry.querySelector('.ob-inc-hourly')?.value) || 0,
            shifts: parseFloat(entry.querySelector('.ob-inc-weekly-shifts')?.value) || 0,
            hoursPerShift: parseFloat(entry.querySelector('.ob-inc-hours-per-shift')?.value) || 0
        });
    });
    const man = monthlyIncomeManYen(incomes, hourly);
    const disp = document.getElementById('income-total-display');
    if (disp) disp.textContent = formatJPY(man);
}

function addFlatIncomeRow() {
    const list = document.getElementById('ob-income-list');
    if (!list) return;
    const idx = list.children.length + 1;
    const entry = document.createElement('div');
    entry.className = 'income-entry glass-panel p-3';
    entry.innerHTML = `
        <button type="button" class="btn-remove-entry" aria-label="この収入を削除">×</button>
        <div class="flex-row gap-2 align-center">
            <select class="ob-inc-type flex-1" aria-label="収入種別">
                <option value="salary">給与(正社員・契約)</option><option value="side">副業</option>
                <option value="pension">年金</option><option value="realestate">不動産収入</option><option value="other">その他</option>
            </select>
            <input type="number" class="ob-inc-amount flex-2" data-unit="man" placeholder="月の手取り" step="1" min="0" aria-label="月額手取り(万円)">
        </div>
        <div class="unit-preview"></div>`;
    list.appendChild(entry);
    entry.querySelector('.btn-remove-entry').addEventListener('click', () => { entry.remove(); updateLiveIncome(); });
    entry.querySelectorAll('input, select').forEach(el => el.addEventListener('input', updateLiveIncome));
    bindUnitPreviews(entry);
}

function addHourlyIncomeRow() {
    const list = document.getElementById('ob-hourly-list');
    if (!list) return;
    const entry = document.createElement('div');
    entry.className = 'hourly-entry glass-panel p-3';
    entry.innerHTML = `
        <button type="button" class="btn-remove-entry" aria-label="この収入を削除">×</button>
        <div class="input-group mb-2"><input type="text" class="ob-inc-job full-width" placeholder="仕事名 (例: カフェ)" aria-label="仕事名"></div>
        <div class="input-row mb-2">
            <div class="input-group"><label class="text-xs">時給(円)</label><input type="number" class="ob-inc-hourly" placeholder="1100" step="50" min="0"></div>
            <div class="input-group"><label class="text-xs">週の回数</label><input type="number" class="ob-inc-weekly-shifts" placeholder="3" min="0" max="7" step="0.5"></div>
            <div class="input-group"><label class="text-xs">1回の時間(h)</label><input type="number" class="ob-inc-hours-per-shift" placeholder="5" min="0" max="24" step="0.5"></div>
        </div>`;
    list.appendChild(entry);
    entry.querySelector('.btn-remove-entry').addEventListener('click', () => { entry.remove(); updateLiveIncome(); });
    entry.querySelectorAll('input').forEach(el => el.addEventListener('input', updateLiveIncome));
}

function validateOnboardingStep(step) {
    let ok = true, msg = '';
    const mark = (el, bad) => { if (el) el.classList.toggle('input-error', bad); };
    if (step === 1) {
        const nameEl = document.getElementById('ob-name');
        const ageEl = document.getElementById('ob-age');
        const name = nameEl?.value.trim();
        const age = parseInt(ageEl?.value, 10);
        if (!name) { ok = false; msg = 'お名前(ニックネーム可)を入力してください。'; mark(nameEl, true); } else mark(nameEl, false);
        if (isNaN(age) || age < 15 || age > 100) { ok = false; msg = msg || '年齢は15〜100歳で入力してください。'; mark(ageEl, true); } else mark(ageEl, false);
    } else if (step === 4) {
        updateLiveIncome();
        const man = monthlyIncomeManYen(collectOnboardingIncomes().incomes, collectOnboardingIncomes().hourly);
        if (man <= 0) { ok = false; msg = '少なくとも1つの収入を入力してください(学生で収入がなければ月0.1など仮の値でもOK)。'; }
    } else if (step === 5) {
        const exp = parseFloat(document.getElementById('ob-expense')?.value);
        const cash = parseFloat(document.getElementById('ob-cash')?.value);
        const inv = parseFloat(document.getElementById('ob-invest')?.value);
        if (isNaN(exp) || exp < 0) { ok = false; msg = '毎月の生活費を入力してください。'; mark(document.getElementById('ob-expense'), true); } else mark(document.getElementById('ob-expense'), false);
        if (isNaN(cash) || cash < 0) { ok = false; msg = msg || '現金・預金額を入力してください(0でも可)。'; mark(document.getElementById('ob-cash'), true); } else mark(document.getElementById('ob-cash'), false);
        if (isNaN(inv) || inv < 0) { mark(document.getElementById('ob-invest'), true); } else mark(document.getElementById('ob-invest'), false);
    }
    if (!ok) showToast(msg, 'error');
    return ok;
}

function collectOnboardingIncomes() {
    const incomes = [];
    document.querySelectorAll('#ob-income-list .income-entry').forEach(entry => {
        const type = entry.querySelector('.ob-inc-type')?.value || 'salary';
        const amount = parseFloat(entry.querySelector('.ob-inc-amount')?.value) || 0;
        if (amount > 0) incomes.push({ type, amount });
    });
    const hourly = [];
    document.querySelectorAll('#ob-hourly-list .hourly-entry').forEach(entry => {
        const h = parseFloat(entry.querySelector('.ob-inc-hourly')?.value) || 0;
        const s = parseFloat(entry.querySelector('.ob-inc-weekly-shifts')?.value) || 0;
        const hps = parseFloat(entry.querySelector('.ob-inc-hours-per-shift')?.value) || 0;
        if (h > 0 && s > 0 && hps > 0) hourly.push({ jobName: entry.querySelector('.ob-inc-job')?.value || '', hourly: h, shifts: s, hoursPerShift: hps });
    });
    return { incomes, hourly };
}

function saveOnboardingStepData(step) {
    if (step === 1) {
        appState.profile.name = document.getElementById('ob-name')?.value.trim() || 'ユーザー';
        appState.profile.age = parseInt(document.getElementById('ob-age')?.value) || 30;
    } else if (step === 2) {
        appState.profile.manualStage = document.getElementById('ob-stage-override')?.value || 'auto';
        updateLifeStage();
    } else if (step === 3) {
        appState.profile.partner = document.getElementById('ob-partner')?.value || 'single';
        appState.profile.children = parseInt(document.getElementById('ob-children')?.value) || 0;
    } else if (step === 4) {
        const { incomes, hourly } = collectOnboardingIncomes();
        appState.incomes = incomes.length ? incomes : [{ type: 'salary', amount: 0.1 }];
        appState.hourlyIncomes = hourly;
    } else if (step === 5) {
        appState.expenses = parseFloat(document.getElementById('ob-expense')?.value) || 20;
        appState.cash = parseFloat(document.getElementById('ob-cash')?.value) || 0;
        appState.investments = parseFloat(document.getElementById('ob-invest')?.value) || 0;
        appState.debts = parseFloat(document.getElementById('ob-debt')?.value) || 0;
    } else if (step === 6) {
        const q = n => parseInt(document.querySelector(`input[name="ob-q${n}"]:checked`)?.value || 3);
        const score = q(1) + q(2) + q(3) + q(4);
        appState.riskTolerance.score = score;
        appState.riskTolerance.level = score <= 7 ? 'safe' : score <= 11 ? 'balanced' : score <= 14 ? 'aggressive' : 'ultra-aggressive';
    } else if (step === 7) {
        appState.goals = [];
        document.querySelectorAll('#ob-goals-grid input[type="checkbox"]:checked').forEach(chk => {
            let amount;
            if (chk.value === 'fire') amount = Math.round(getFireTarget());
            else if (chk.value === 'retirement') amount = 2000;
            else if (chk.value === 'house') amount = 3000;
            else if (chk.value === 'education') amount = 1000;
            else amount = 500;
            appState.goals.push({ id: uid('goal'), type: chk.value, targetAmount: amount, targetAge: appState.profile.age + 10 });
        });
    }
    saveState();
}

let onboardingBound = false;
function bindOnboardingEvents() {
    if (onboardingBound) return;
    onboardingBound = true;
    document.getElementById('btn-add-income')?.addEventListener('click', addFlatIncomeRow);
    document.getElementById('btn-add-hourly')?.addEventListener('click', addHourlyIncomeRow);
    document.querySelectorAll('#ob-step-4 input, #ob-step-4 select').forEach(el => el.addEventListener('input', updateLiveIncome));
    document.getElementById('ob-stage-override')?.addEventListener('change', updateOnboardingView);

    document.getElementById('btn-ob-next')?.addEventListener('click', () => {
        if (!validateOnboardingStep(onboardingState.currentStep)) return;
        saveOnboardingStepData(onboardingState.currentStep);
        if (onboardingState.currentStep < onboardingState.totalSteps) { onboardingState.currentStep++; updateOnboardingView(); }
    });
    document.getElementById('btn-ob-prev')?.addEventListener('click', () => {
        if (onboardingState.currentStep > 1) { onboardingState.currentStep--; updateOnboardingView(); }
    });
    document.getElementById('btn-ob-finish')?.addEventListener('click', () => {
        if (!validateOnboardingStep(onboardingState.currentStep)) return;
        saveOnboardingStepData(onboardingState.currentStep);
        appState.onboardingComplete = true;
        appState.actionItems = [];
        saveState();
        showToast('設定完了！ようこそ LifeWealth Pro へ。', 'success');
        initApp();
    });
    bindUnitPreviews(document.getElementById('onboarding-overlay') || document);
}

/* ---- Global events ---- */
function bindGlobalEvents() {
    if (window._globalBound) return;
    window._globalBound = true;

    document.querySelectorAll('.sidebar-nav .nav-item, .mobile-nav .mobile-nav-item').forEach(el => {
        el.addEventListener('click', (e) => { e.preventDefault(); const s = e.currentTarget.getAttribute('data-section'); if (s) app.navigateTo(s); });
    });
    document.querySelectorAll('.mobile-menu-link').forEach(el => {
        el.addEventListener('click', (e) => { e.preventDefault(); const href = e.currentTarget.getAttribute('href'); if (href?.startsWith('#')) app.navigateTo(href.slice(1)); });
    });
    document.getElementById('mobile-menu-btn')?.addEventListener('click', () => document.getElementById('mobile-menu-overlay')?.classList.remove('hidden'));
    document.getElementById('mobile-menu-close')?.addEventListener('click', () => document.getElementById('mobile-menu-overlay')?.classList.add('hidden'));

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const tabId = e.currentTarget.getAttribute('data-tab');
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            e.currentTarget.classList.add('active');
            document.querySelectorAll('.tab-content').forEach(tc => { tc.classList.add('hidden'); tc.classList.remove('active'); });
            const t = document.getElementById(`tab-${tabId}`);
            if (t) { t.classList.remove('hidden'); t.classList.add('active'); }
            renderSimulatorTab(tabId);
        });
    });

    document.getElementById('mode-beginner-radio')?.addEventListener('change', () => updateUIMode('beginner'));
    document.getElementById('mode-pro-radio')?.addEventListener('change', () => updateUIMode('pro'));

    document.getElementById('btn-notifications')?.addEventListener('click', () => showToast('資産形成は順調です。年1回のリバランスを検討しましょう。', 'info', 5000));

    document.getElementById('btn-add-goal')?.addEventListener('click', openGoalForm);
    document.getElementById('btn-add-event')?.addEventListener('click', openEventForm);

    document.querySelectorAll('.preset-badge').forEach(b => {
        b.addEventListener('click', (e) => {
            const type = e.target.getAttribute('data-event');
            const y = new Date().getFullYear();
            const presets = { marriage: { name: '結婚', year: y + 2, cost: 300 }, child: { name: '出産', year: y + 3, cost: 100 }, house: { name: '住宅購入(頭金)', year: y + 5, cost: 1000 }, job_change: { name: '転職', year: y + 1, cost: 0 } };
            const ev = presets[type];
            if (ev) { appState.lifeEvents.push({ id: uid('ev'), ...ev }); saveState(); renderLifePlan(); showToast(`「${ev.name}」を追加しました。`, 'success'); }
        });
    });

    // Settings
    document.getElementById('set-name')?.addEventListener('change', (e) => { appState.profile.name = e.target.value.trim() || 'ユーザー'; saveState(); renderSidebar(); showToast('お名前を更新しました。', 'info'); });
    document.getElementById('set-age')?.addEventListener('change', (e) => {
        const age = parseInt(e.target.value, 10);
        if (!isNaN(age) && age >= 15 && age <= 100) { appState.profile.age = age; updateLifeStage(); renderSidebar(); showToast('年齢を更新しました。', 'info'); }
        else showToast('15〜100歳で入力してください。', 'warning');
    });
    document.getElementById('set-lifestage')?.addEventListener('change', (e) => { appState.profile.manualStage = e.target.value; updateLifeStage(); renderSidebar(); showToast('ライフステージを更新しました。', 'info'); });
    const numSet = (id, key) => document.getElementById(id)?.addEventListener('change', (e) => { const n = parseFloat(e.target.value); if (!isNaN(n) && n >= 0) { appState[key] = n; saveState(); recordAssetSnapshot(); showToast('更新しました。', 'info'); } });
    numSet('set-cash', 'cash'); numSet('set-invest', 'investments'); numSet('set-expense', 'expenses');

    // Data management
    document.getElementById('btn-export')?.addEventListener('click', exportData);
    document.getElementById('btn-import')?.addEventListener('click', () => document.getElementById('import-file')?.click());
    document.getElementById('import-file')?.addEventListener('change', (e) => { if (e.target.files[0]) importData(e.target.files[0]); });
    document.getElementById('btn-reset-data')?.addEventListener('click', () => {
        openConfirm({ title: 'すべてのデータを削除', message: 'すべての入力データを削除して初期状態に戻します。削除後も数秒間は「元に戻す」で復元できます。よろしいですか？', confirmLabel: '削除する', danger: true, onConfirm: resetState });
    });
    document.getElementById('btn-restart-onboarding')?.addEventListener('click', () => {
        appState.onboardingComplete = false; saveState(); showToast('オンボーディングを再開します。', 'info'); setTimeout(() => location.reload(), 500);
    });

    // 今月の入金記録
    document.getElementById('btn-record-contrib')?.addEventListener('click', () => {
        const el = document.getElementById('contrib-input');
        const v = parseFloat(el?.value);
        if (isNaN(v) || v < 0) { showToast('金額（万円）を正しく入力してください。', 'warning'); return; }
        recordContribution(v);
        renderDashboard();
        showToast(`今月の積立 ${formatJPY(v)} を記録しました。`, 'success');
    });

    // 趣向診断・プラン
    document.getElementById('btn-open-pref-quiz')?.addEventListener('click', openPreferenceQuiz);
    document.getElementById('btn-plan-redo')?.addEventListener('click', openPreferenceQuiz);
    document.getElementById('btn-plan-apply')?.addEventListener('click', () => {
        const v = parseFloat(document.getElementById('plan-monthly-input')?.value);
        appState.planMonthly = isNaN(v) ? null : Math.max(0, v);
        saveState();
        renderPlanSection();
        showToast('プランを更新しました。', 'info');
    });

    document.getElementById('modal-close-btn')?.addEventListener('click', closeModal);
    document.getElementById('modal-container')?.addEventListener('click', (e) => { if (e.target.id === 'modal-container') closeModal(); });
}

if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', initApp);
}


/* ==================== 11. MONTHLY CONTRIBUTION (今月の入金) ==================== */

function formatYen(yen) {
    if (yen === null || yen === undefined || isNaN(yen)) return '¥0';
    return '¥' + Math.round(yen).toLocaleString('ja-JP');
}

function getTotalContributed() {
    return (appState.contributions || []).reduce((a, c) => a + (parseFloat(c.amount) || 0), 0);
}

function thisMonthContribution() {
    const ym = currentYM();
    const e = (appState.contributions || []).find(c => c.ym === ym);
    return e ? (parseFloat(e.amount) || 0) : 0;
}

// 今月の積立を記録。同月に再記録した場合は差分だけ投資資産に反映(二重計上を防ぐ)。
function recordContribution(amountManYen) {
    amountManYen = Math.max(0, parseFloat(amountManYen) || 0);
    const ym = currentYM();
    if (!Array.isArray(appState.contributions)) appState.contributions = [];
    let e = appState.contributions.find(c => c.ym === ym);
    const prev = e ? (parseFloat(e.amount) || 0) : 0;
    if (e) e.amount = amountManYen;
    else appState.contributions.push({ ym, amount: amountManYen });
    const delta = amountManYen - prev;
    appState.investments = Math.max(0, (parseFloat(appState.investments) || 0) + delta);
    recordAssetSnapshot(); // saveState を内包
}

function renderContributionCard() {
    const input = document.getElementById('contrib-input');
    if (input && input.value === '') { const tm = thisMonthContribution(); if (tm > 0) input.value = tm; }
    const status = document.getElementById('contrib-status');
    if (status) {
        const tm = thisMonthContribution();
        status.innerHTML = tm > 0
            ? `今月（${currentYM()}）の記録: <strong class="text-cyan">${formatJPY(tm)}</strong>`
            : `今月（${currentYM()}）はまだ記録がありません。`;
    }
    const cum = document.getElementById('contrib-cumulative');
    if (cum) cum.textContent = formatJPY(getTotalContributed());
    const hist = (appState.contributions || []).slice(-12);
    if (hist.length) drawBarChart('contribChart', hist.map(h => h.ym.slice(2)), hist.map(h => parseFloat(h.amount) || 0), 'hsl(145,65%,55%)');
    const list = document.getElementById('contrib-history');
    if (list) {
        const items = [...(appState.contributions || [])].slice(-6).reverse();
        list.innerHTML = items.length
            ? items.map(h => `<div class="flex-row justify-space-between text-sm contrib-hist-row"><span class="text-muted">${escapeHTML(h.ym)}</span><span>${formatJPY(h.amount)}</span></div>`).join('')
            : '<p class="text-muted text-sm">まだ記録がありません。</p>';
    }
}


/* ==================== 12. CONCRETE PLAN ENGINE (趣向診断→具体プラン) ==================== */

const PLAN_PRODUCTS = {
    world_stock: { name: 'eMAXIS Slim 全世界株式(オール・カントリー)', cat: '株式', fee: '0.05775%' },
    us_stock: { name: 'eMAXIS Slim 米国株式(S&P500)', cat: '株式', fee: '0.09372%' },
    dev_hedge: { name: 'iシェアーズ 先進国株式(為替ヘッジあり)', cat: '株式(ヘッジ)', fee: '0.18%' },
    esg_stock: { name: 'eMAXIS Slim 先進国株式(ESG)', cat: '株式(ESG)', fee: '0.16%' },
    tech_stock: { name: 'iFreeNEXT NASDAQ100', cat: '株式(成長)', fee: '0.20%' },
    dividend: { name: 'SBI・V・米国高配当株式(VYM)', cat: '株式(高配当)', fee: '0.1238%' },
    jp_stock: { name: 'eMAXIS Slim 国内株式(TOPIX)', cat: '株式(国内)', fee: '0.143%' },
    dev_bond: { name: 'eMAXIS Slim 先進国債券', cat: '債券', fee: '0.154%' },
    jp_bond: { name: 'eMAXIS Slim 国内債券', cat: '債券(国内)', fee: '0.132%' },
    reit: { name: 'eMAXIS Slim 先進国リート', cat: 'REIT', fee: '0.22%' },
    gold: { name: 'SBI・iシェアーズ・ゴールド(為替ヘッジなし)', cat: 'コモディティ(金)', fee: '0.1838%' },
    balanced: { name: 'eMAXIS Slim バランス(8資産均等型)', cat: 'バランス', fee: '0.143%' },
    cash: { name: '個人向け国債・普通預金・MMF', cat: '現金等', fee: '—' }
};

// 各商品の資産クラス・エクスポージャー(近似)。表示商品と統計指標を一致させるために使用。
const PRODUCT_EXPOSURE = {
    world_stock: { developed_stock: 0.80, emerging_stock: 0.12, domestic_stock: 0.08 },
    us_stock: { developed_stock: 1.0 },
    dev_hedge: { developed_stock: 1.0 },
    esg_stock: { developed_stock: 1.0 },
    tech_stock: { developed_stock: 0.7, emerging_stock: 0.3 }, // 高ボラを近似
    dividend: { developed_stock: 1.0 },
    jp_stock: { domestic_stock: 1.0 },
    dev_bond: { developed_bond: 1.0 },
    jp_bond: { domestic_bond: 1.0 },
    reit: { reit: 1.0 },
    gold: { reit: 1.0 }, // 統計上はオルタナ(REIT)近似
    balanced: { domestic_stock: 0.125, developed_stock: 0.125, emerging_stock: 0.125, domestic_bond: 0.125, developed_bond: 0.25, reit: 0.25 },
    cash: { cash: 1.0 }
};

function _normMap(m) { let s = 0; for (const k in m) s += (m[k] || 0); if (s > 0) for (const k in m) m[k] = (m[k] || 0) / s; return m; }

// 純関数: 趣向(prefs) + リスク許容度(level) + 毎月積立(万円) から具体プランを算出
function buildConcretePlan(prefs, level, monthlyManYen, currentInvestManYen) {
    prefs = prefs || {};
    level = MODEL_PORTFOLIOS[level] ? level : 'balanced';
    monthlyManYen = Math.max(0, parseFloat(monthlyManYen) || 0);
    currentInvestManYen = Math.max(0, parseFloat(currentInvestManYen) || 0);
    const effort = prefs.effort || 'balanced';
    const theme = prefs.theme || 'world';
    const fx = prefs.fx || 'ok';
    const gold = !!prefs.gold;
    const purpose = prefs.purpose || 'growth';

    // --- 7資産クラスのウェイト(リスク統計用) ---
    const W = {}; ASSET_KEYS.forEach(k => W[k] = (MODEL_PORTFOLIOS[level][k] || 0));
    if (fx === 'yen_pref') {
        const ds = W.developed_stock * 0.35; W.developed_stock -= ds; W.domestic_stock += ds;
        const db = W.developed_bond * 0.35; W.developed_bond -= db; W.domestic_bond += db;
    }
    if (purpose === 'preserve') {
        const eq = W.developed_stock + W.domestic_stock + W.emerging_stock;
        const move = eq * 0.2;
        if (eq > 0) { const f = (eq - move) / eq; W.developed_stock *= f; W.domestic_stock *= f; W.emerging_stock *= f; }
        W.developed_bond += move * 0.6; W.domestic_bond += move * 0.4;
    }
    if (theme === 'growth' && ['balanced', 'aggressive', 'ultra-aggressive'].includes(level)) {
        const b = (W.domestic_bond + W.developed_bond) * 0.3;
        W.domestic_bond *= 0.7; W.developed_bond *= 0.7;
        W.developed_stock += b * 0.6; W.emerging_stock += b * 0.4;
    }
    _normMap(W);

    // 金(ゴールド)スリーブ量(株式から捻出。統計は商品エクスポージャーで後計算)
    let goldPct = 0;
    if (gold) {
        const eq = W.domestic_stock + W.developed_stock + W.emerging_stock;
        goldPct = Math.min(0.08, eq * 0.15);
    }

    // --- 商品スリーブ(表示・毎月金額) ---
    const eqPct = Math.max(0, W.domestic_stock + W.developed_stock + W.emerging_stock - goldPct);
    const bondPct = W.domestic_bond + W.developed_bond;
    const reitPct = W.reit;
    const cashPct = W.cash;
    const primaryEq = theme === 'us' ? 'us_stock' : theme === 'esg' ? 'esg_stock' : (fx === 'yen_pref' ? 'dev_hedge' : 'world_stock');
    let sleeves = [];

    if (effort === 'hands_off') {
        const eqKey = theme === 'us' ? 'us_stock' : theme === 'esg' ? 'esg_stock' : 'world_stock';
        if (eqPct + reitPct * 0.5 > 0) sleeves.push({ key: eqKey, pct: eqPct + reitPct * 0.5 });
        const defensive = bondPct + reitPct * 0.5;
        if (defensive > 0) sleeves.push({ key: 'balanced', pct: defensive });
        if (goldPct > 0) sleeves.push({ key: 'gold', pct: goldPct });
        if (cashPct > 0) sleeves.push({ key: 'cash', pct: cashPct });
    } else {
        let mainEqPct = eqPct;
        if (theme === 'dividend') { const s = eqPct * 0.4; sleeves.push({ key: 'dividend', pct: s }); mainEqPct -= s; }
        else if (theme === 'growth') { const s = eqPct * 0.35; sleeves.push({ key: 'tech_stock', pct: s }); mainEqPct -= s; }
        else if (purpose === 'income') { const s = eqPct * 0.35; sleeves.push({ key: 'dividend', pct: s }); mainEqPct -= s; }
        if (mainEqPct > 0) sleeves.push({ key: primaryEq, pct: mainEqPct });
        if (bondPct > 0) {
            if (fx === 'yen_pref') { sleeves.push({ key: 'jp_bond', pct: bondPct * 0.5 }); sleeves.push({ key: 'dev_bond', pct: bondPct * 0.5 }); }
            else sleeves.push({ key: 'dev_bond', pct: bondPct });
        }
        if (reitPct > 0) sleeves.push({ key: 'reit', pct: reitPct });
        if (goldPct > 0) sleeves.push({ key: 'gold', pct: goldPct });
        if (cashPct > 0) sleeves.push({ key: 'cash', pct: cashPct });
    }

    // 同一商品をマージ + 正規化
    const merged = {};
    sleeves.forEach(s => { merged[s.key] = (merged[s.key] || 0) + s.pct; });
    let ssum = 0; for (const k in merged) ssum += merged[k];
    const finalSleeves = Object.entries(merged).map(([key, pct]) => ({ key, pct: ssum > 0 ? pct / ssum : 0 }));
    finalSleeves.sort((a, b) => b.pct - a.pct);

    // 毎月金額(円)を端数調整して合計一致
    const totalYen = Math.round(monthlyManYen * 10000);
    let assigned = 0;
    finalSleeves.forEach(s => { s.monthlyYen = Math.floor(totalYen * s.pct); assigned += s.monthlyYen; });
    let rem = totalYen - assigned;
    for (let i = 0; i < finalSleeves.length && rem > 0; i++) { finalSleeves[i].monthlyYen++; rem--; }
    finalSleeves.forEach(s => { const p = PLAN_PRODUCTS[s.key]; s.name = p.name; s.cat = p.cat; s.fee = p.fee; });

    // 統計指標は「表示している商品」の実エクスポージャーから算出(表示と指標を一致させる)
    const exp = {}; ASSET_KEYS.forEach(k => exp[k] = 0);
    finalSleeves.forEach(s => { const e = PRODUCT_EXPOSURE[s.key] || {}; for (const k in e) exp[k] += s.pct * e[k]; });
    _normMap(exp);
    const stats = portfolioStats(exp, 0.001);

    // 20年プロジェクション(GBM)
    const years = 20;
    const mc = runMonteCarlo(currentInvestManYen, monthlyManYen, years, stats.mu, stats.vol, 400);
    const projection = { years, medianManYen: mc.p50[years], p25ManYen: mc.p25[years], p75ManYen: mc.p75[years], principalManYen: currentInvestManYen + monthlyManYen * 12 * years };

    // ナラティブ(ルールベース)
    const themeName = { world: '全世界に幅広く分散', us: '米国中心', dividend: '配当(インカム)重視', esg: 'ESG・持続可能性重視', growth: '成長分野重視' }[theme];
    const effortName = { hands_off: '手間をかけたくない', balanced: '標準的な手間', hands_on: 'こまめに管理' }[effort];
    const narrative = [];
    narrative.push(`あなたの選好: ${themeName}／${effortName}／${fx === 'yen_pref' ? '円建て安心重視' : '外貨もOK'}。`);
    narrative.push(`リスク許容度は「${RISK_LABEL[level]}」。この組み合わせで、期待リターン 年${(stats.mu * 100).toFixed(1)}%、想定変動 ±${(stats.vol * 100).toFixed(0)}% を目安にしています。`);
    if (effort === 'hands_off') narrative.push('手間を最小化するため、1〜2本の投資信託で完結する構成にしました。年1回ほど残高を眺めるだけでOKです。');
    if (theme === 'us') narrative.push('米国の成長を重視する希望を反映し、株式の中核を S&P500 にしています。');
    if (theme === 'dividend' || purpose === 'income') narrative.push('配当・インカム重視のため、米国高配当(VYM)を組み入れています。');
    if (theme === 'growth') narrative.push('成長分野の希望を反映し、NASDAQ100 を一部組み入れています（値動きは大きめです）。');
    if (theme === 'esg') narrative.push('社会的意義を重視する希望を反映し、ESG 型の株式ファンドを中核にしています。');
    if (fx === 'yen_pref') narrative.push('為替変動が不安とのことなので、国内資産と為替ヘッジ商品を厚めにしています。');
    if (gold) narrative.push(`インフレ・有事への備えとして、金(ゴールド)を約${Math.round(goldPct * 100)}%組み入れています。`);
    if (purpose === 'preserve') narrative.push('「なるべく減らさない」ことを優先し、債券・現金の比率を高めています。');
    narrative.push('毎月同じ金額を続ける「ドルコスト平均法」で、値動きを気にせず淡々と積み立てるのが成功の近道です。');

    return { level, prefs, monthlyManYen, currentInvestManYen, statsWeights: exp, stats, sleeves: finalSleeves, projection, narrative, goldPct, mc };
}

function getPlanMonthly() {
    if (appState.planMonthly != null && !isNaN(appState.planMonthly)) return Math.max(0, appState.planMonthly);
    return Math.max(0, Math.round(getMonthlySaving())) || 3;
}

const PLAN_COLORS = ['#00B4D8', '#9D4EDD', '#2EC4B6', '#FF9F1C', '#E71D36', '#FFCA3A', '#8D99AE', '#4CC9F0'];

function renderPlanSection() {
    const empty = document.getElementById('plan-empty');
    const result = document.getElementById('plan-result');
    const mInput = document.getElementById('plan-monthly-input');
    if (mInput && mInput.value === '') mInput.value = getPlanMonthly();
    bindUnitPreviews(document.getElementById('section-plan') || document);

    if (!appState.preferences) {
        if (empty) empty.classList.remove('hidden');
        if (result) result.classList.add('hidden');
        return;
    }
    if (empty) empty.classList.add('hidden');
    if (result) result.classList.remove('hidden');

    const monthly = getPlanMonthly();
    const plan = buildConcretePlan(appState.preferences, appState.riskTolerance.level, monthly, appState.investments);
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };

    const sumEl = document.getElementById('plan-summary');
    if (sumEl) sumEl.innerHTML = `毎月 <strong class="text-cyan">${formatJPY(monthly)}</strong> を、下記の配分で積み立てるプランです（タイプ: ${RISK_LABEL[plan.level]}）。`;

    drawDonutChart('planDonutChart', plan.sleeves.map(s => s.pct * 100), PLAN_COLORS);

    const tbl = document.getElementById('plan-products');
    if (tbl) {
        tbl.innerHTML = plan.sleeves.map((s, i) => `
            <div class="plan-prod-row">
                <span class="legend-color" style="background:${PLAN_COLORS[i % PLAN_COLORS.length]}"></span>
                <div class="plan-prod-main"><div class="plan-prod-name">${escapeHTML(s.name)}</div><div class="text-xs text-muted">${escapeHTML(s.cat)}・信託報酬 ${escapeHTML(s.fee)}</div></div>
                <div class="plan-prod-nums"><div class="plan-prod-pct">${(s.pct * 100).toFixed(0)}%</div><div class="text-cyan plan-prod-yen">${formatYen(s.monthlyYen)}/月</div></div>
            </div>`).join('');
    }

    set('plan-exp-return', (plan.stats.mu * 100).toFixed(1) + '%');
    set('plan-exp-vol', '±' + (plan.stats.vol * 100).toFixed(0) + '%');
    set('plan-exp-var', (plan.stats.var95 * 100).toFixed(1) + '%');
    set('plan-proj-median', formatJPY(plan.projection.medianManYen));
    set('plan-proj-range', `${formatJPY(plan.projection.p25ManYen)} 〜 ${formatJPY(plan.projection.p75ManYen)}`);
    set('plan-proj-principal', formatJPY(plan.projection.principalManYen));

    drawLineChart('planProjChart', plan.mc.labels, [
        { id: 'p75', data: plan.mc.p75, hideLine: true },
        { id: 'p25', data: plan.mc.p25, hideLine: true },
        { id: 'median', data: plan.mc.p50, borderColor: 'hsl(190,95%,55%)', borderWidth: 2.5 }
    ]);

    const nar = document.getElementById('plan-narrative');
    if (nar) nar.innerHTML = plan.narrative.map(s => `<li>${escapeHTML(s)}</li>`).join('');
}

function openPreferenceQuiz() {
    const p = appState.preferences || {};
    const monthlyDefault = getPlanMonthly();
    const rg = (name, opts, cur) => opts.map(o => `<label class="pref-opt"><input type="radio" name="${name}" value="${o.v}" ${o.v === cur ? 'checked' : ''}><span>${escapeHTML(o.l)}</span></label>`).join('');
    openModal(`
        <h2 class="mb-2 text-cyan">趣向診断</h2>
        <p class="text-sm text-muted mb-4">5つの質問に答えると、あなたに合った具体的な運用プラン（商品名・毎月の金額）を算出します。</p>
        <form id="pref-form">
            <div class="pref-q"><p class="font-bold mb-2">Q1. 投資にかけたい手間は？</p>${rg('pref-effort', [{ v: 'hands_off', l: 'できるだけ放置したい' }, { v: 'balanced', l: '標準的でOK' }, { v: 'hands_on', l: 'こまめに管理したい' }], p.effort || 'balanced')}</div>
            <div class="pref-q"><p class="font-bold mb-2">Q2. 関心のあるテーマは？</p>${rg('pref-theme', [{ v: 'world', l: '全世界に幅広く分散' }, { v: 'us', l: '米国を中心に' }, { v: 'dividend', l: '配当（インカム）重視' }, { v: 'esg', l: 'ESG・社会的意義' }, { v: 'growth', l: '成長分野（テック等）' }], p.theme || 'world')}</div>
            <div class="pref-q"><p class="font-bold mb-2">Q3. 為替の変動については？</p>${rg('pref-fx', [{ v: 'ok', l: '外貨建てでもOK' }, { v: 'yen_pref', l: 'なるべく円建てで安心したい' }], p.fx || 'ok')}</div>
            <div class="pref-q"><p class="font-bold mb-2">Q4. 金（ゴールド）など実物資産は？</p>${rg('pref-gold', [{ v: 'yes', l: '少し入れたい' }, { v: 'no', l: '不要' }], p.gold ? 'yes' : 'no')}</div>
            <div class="pref-q"><p class="font-bold mb-2">Q5. いちばんの目的は？</p>${rg('pref-purpose', [{ v: 'growth', l: '長期で増やす' }, { v: 'income', l: '配当・インカム収入' }, { v: 'preserve', l: 'なるべく減らさない' }], p.purpose || 'growth')}</div>
            <div class="input-group mt-3"><label for="pref-monthly">毎月の積立額（万円）</label><input type="number" id="pref-monthly" data-unit="man" value="${monthlyDefault}" min="0" step="1"><div class="unit-preview"></div></div>
            <div class="flex-row gap-2 justify-end mt-4"><button type="button" class="btn btn-outline" onclick="closeModal()">キャンセル</button><button type="submit" class="btn btn-primary">プランを作成</button></div>
        </form>
    `);
    bindUnitPreviews(document.getElementById('modal-body'));
    document.getElementById('pref-form')?.addEventListener('submit', (e) => {
        e.preventDefault();
        const val = n => document.querySelector(`input[name="${n}"]:checked`)?.value;
        appState.preferences = { effort: val('pref-effort'), theme: val('pref-theme'), fx: val('pref-fx'), gold: val('pref-gold') === 'yes', purpose: val('pref-purpose') };
        const m = parseFloat(document.getElementById('pref-monthly')?.value);
        appState.planMonthly = isNaN(m) ? null : Math.max(0, m);
        saveState();
        closeModal();
        showToast('あなたの運用プランを作成しました。', 'success');
        app.navigateTo('plan');
    });
}
G.openPreferenceQuiz = openPreferenceQuiz;


/* ==================== EXPORTS (Node test only) ==================== */
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        formatJPY, formatCompact, formatYen, monthlyIncomeManYen, runMonteCarlo, boxMuller,
        ASSET_KEYS, MUS, VOLS, CORR, MODEL_PORTFOLIOS,
        buildCovariance, cholesky, portfolioStats, getModelPortfolio, sampleFrontier,
        fireTarget, migrate, determineLifeStage,
        buildConcretePlan, PLAN_PRODUCTS
    };
}
