/**
 * LifeWealth Pro v3 — AI アシスタント層
 *
 * 設計方針(重要):
 *  1. 数値は絶対にLLMに計算させない。決定的エンジン(app.js)の計算結果のみを文脈として渡し、
 *     LLMは「説明・言い換え・優先付け」だけを担当する。
 *  2. 外部APIへ送るのは比率・属性のみ(匿名化)。金額・氏名は送らない。
 *  3. 既定はOFF。未設定でもアプリは決定的ロジックで完全動作する。
 *  4. 出力は必ずエスケープして表示し、投資助言ではない旨を併記する。
 *
 * プロバイダ:
 *  - 'off'    : LLM不使用(既定)。決定的テンプレートで応答。
 *  - 'webllm' : ブラウザ内推論。データは端末外に出ない。要WebGPU・初回モデルDL。
 *  - 'gemini' : 利用者自身のAPIキー(BYOK)。無料枠あり。匿名化コンテキストのみ送信。
 */

const AI_SETTINGS_KEY = 'lifewealth_ai_settings';
const AI_DEFAULTS = {
    provider: 'off',           // 'off' | 'webllm' | 'gemini'
    geminiKey: '',
    webllmModel: 'Llama-3.2-1B-Instruct-q4f32_1-MLC',
    consentExternal: false,    // 外部送信への明示同意
    tone: 'friendly'           // 'friendly' | 'concise' | 'detailed'
};

const AI_MODELS = [
    { id: 'Llama-3.2-1B-Instruct-q4f32_1-MLC', label: 'Llama 3.2 1B (約0.9GB・軽量)', size: '約0.9GB' },
    { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 1.5B (約1.1GB・バランス)', size: '約1.1GB' },
    { id: 'Phi-3.5-mini-instruct-q4f16_1-MLC', label: 'Phi-3.5 mini (約2.2GB・高品質)', size: '約2.2GB' }
];

function loadAISettings() {
    try {
        const raw = localStorage.getItem(AI_SETTINGS_KEY);
        if (raw) return Object.assign({}, AI_DEFAULTS, JSON.parse(raw));
    } catch (e) { /* ignore */ }
    return Object.assign({}, AI_DEFAULTS);
}

function saveAISettings(s) {
    try { localStorage.setItem(AI_SETTINGS_KEY, JSON.stringify(s)); } catch (e) { /* ignore */ }
}

const aiSettings = (typeof localStorage !== 'undefined') ? loadAISettings() : Object.assign({}, AI_DEFAULTS);


/* ==================== 1. 匿名化コンテキスト構築 ==================== */

function ageBand(age) {
    if (!age || isNaN(age)) return '不明';
    if (age < 20) return '10代';
    if (age < 30) return '20代';
    if (age < 40) return '30代';
    if (age < 50) return '40代';
    if (age < 60) return '50代';
    return '60代以上';
}

function debtDescriptor(debts, debtRate) {
    if (!debts || debts <= 0) return 'なし';
    if (debtRate >= 0.06) return `高金利あり(年${(debtRate * 100).toFixed(1)}%)`;
    return `低金利のみ(年${(debtRate * 100).toFixed(1)}%)`;
}

/**
 * 外部送信用の匿名化コンテキスト。
 * 金額・氏名・具体的な保有額は含めない。比率と区分のみ。
 */
function buildAIContext(state, health, plan, market) {
    const monthlyIncome = state.__monthlyIncome || 0;
    const savingRate = monthlyIncome > 0 ? ((monthlyIncome - state.expenses) / monthlyIncome) * 100 : 0;
    const emergencyMonths = state.expenses > 0 ? state.cash / state.expenses : 0;
    const total = (state.cash || 0) + (state.investments || 0);
    const cashRatio = total > 0 ? (state.cash / total) * 100 : 0;

    const ctx = {
        利用者区分: {
            年代: ageBand(state.profile && state.profile.age),
            ライフステージ: state.profile ? state.profile.lifeStage : 'unknown',
            家族構成: (state.profile && state.profile.partner === 'married') ? '配偶者あり' : '単身',
            子供の人数: state.profile ? (state.profile.children || 0) : 0
        },
        家計の状態: {
            貯蓄率: Math.round(savingRate) + '%',
            生活防衛資金: emergencyMonths.toFixed(1) + 'ヶ月分',
            現金比率: Math.round(cashRatio) + '%',
            負債: debtDescriptor(state.debts, state.debtRate),
            家計スコア: health ? health.score : null,
            現在の段階: health ? health.stage : null
        },
        投資方針: {
            リスク許容度: state.riskTolerance ? state.riskTolerance.level : 'balanced',
            趣向: state.preferences || '未診断'
        },
        市場: market && market.fx ? { ドル円: market.fx.usdjpy, 基準日: market.fx.date } : null
    };

    if (plan) {
        ctx.推奨プラン = {
            配分: plan.sleeves.map(s => ({ 商品: s.name, 比率: Math.round(s.pct * 100) + '%' })),
            期待リターン: (plan.stats.mu * 100).toFixed(1) + '%',
            想定変動: (plan.stats.vol * 100).toFixed(0) + '%',
            最大下落目安: (plan.stats.var95 * 100).toFixed(1) + '%'
        };
    }
    return ctx;
}

// ブラウザ内実行(WebLLM)向け: 端末外に出ないため金額を含めてよい詳細版
function buildLocalContext(state, health, plan, market) {
    const ctx = buildAIContext(state, health, plan, market);
    ctx.金額情報 = {
        現金: Math.round(state.cash) + '万円',
        投資資産: Math.round(state.investments) + '万円',
        毎月の生活費: Math.round(state.expenses) + '万円',
        毎月の貯蓄可能額: health ? Math.round(health.saving) + '万円' : null,
        投資に回せる目安: health ? Math.round(health.investableMonthly) + '万円/月' : null
    };
    return ctx;
}


/* ==================== 2. プロンプト構築 ==================== */

const SYSTEM_PROMPT = `あなたは日本の個人向け資産形成アプリ「LifeWealth Pro」に組み込まれた、金融に詳しいアシスタントです。

厳守事項:
- あなたは計算をしません。提示された「計算結果」の数値のみを使い、自分で新しい数値を作らないでください。
- 特定の個別株や暗号資産の売買を推奨しないでください。
- 断定的な利益予測をせず、「〜の傾向があります」「〜が一般的です」と表現してください。
- 投資助言ではなく一般的な情報提供であることを前提に、丁寧でわかりやすい日本語で答えてください。
- 専門用語には短い言い換えを添えてください（例: ボラティリティ=値動きの大きさ）。
- 回答は簡潔に。箇条書きを活用し、300文字程度を目安にしてください。
- 利用者の家計段階(stage)を最優先し、投資より先にやるべきこと(生活防衛資金・高金利返済)があるならそれを伝えてください。`;

const TASK_PROMPTS = {
    explain_plan: 'このポートフォリオがなぜこの配分になっているのか、初心者にもわかるように説明してください。',
    next_action: '今の状況で、次に取るべき行動を優先順に3つ、具体的に教えてください。',
    explain_term: (term) => `「${term}」について、この利用者の状況に即して、やさしく説明してください。`,
    summarize_market: '現在の為替水準が、この利用者の資産運用にどう影響しうるか、簡潔に説明してください。',
    chat: null
};

function buildPrompt(taskKey, userMessage, context) {
    const instruction = typeof TASK_PROMPTS[taskKey] === 'function'
        ? TASK_PROMPTS[taskKey](userMessage)
        : (TASK_PROMPTS[taskKey] || userMessage || '');
    return `${SYSTEM_PROMPT}

## 利用者の状況（アプリが計算した確定値。この数値のみを使うこと）
${JSON.stringify(context, null, 1)}

## 依頼
${instruction}`;
}


/* ==================== 3. プロバイダ実装 ==================== */

// --- 3a. 決定的フォールバック(LLM未使用時) ---
function deterministicAnswer(taskKey, userMessage, context) {
    const stage = context.家計の状態 && context.家計の状態.現在の段階;
    const stageAdvice = {
        fix_budget: '今は収支がマイナスの状態です。まず固定費（通信・保険・サブスク）を見直し、毎月の収支をプラスにすることが最優先です。',
        build_emergency: 'まず生活防衛資金（生活費3〜6ヶ月分）を現金で確保しましょう。これがないと、相場が下がったときに投資を取り崩すことになり損失が確定してしまいます。',
        repay_debt: '高金利の借入があります。返済は「確実なリターン」なので、不確実な投資より優先するのが合理的です。',
        partial: '土台はほぼ整っています。無理のない範囲で、毎月の積立を始めていきましょう。',
        invest: '土台は万全です。毎月の積立を継続し、年1回のリバランスを習慣にしましょう。'
    }[stage] || '';

    if (taskKey === 'explain_plan' && context.推奨プラン) {
        const list = context.推奨プラン.配分.map(a => `・${a.商品}: ${a.比率}`).join('\n');
        return `あなたのリスク許容度と趣向に合わせた配分です。\n\n${list}\n\n期待リターンは年${context.推奨プラン.期待リターン}、値動きの幅は±${context.推奨プラン.想定変動}程度を想定しています。値動きの異なる資産を組み合わせることで、リターンを保ちながらリスクを抑える狙いがあります。\n\n${stageAdvice}`;
    }
    if (taskKey === 'next_action') {
        return `${stageAdvice}\n\n「タスク管理」画面に、あなたの状況から自動生成された具体的なやることリストがあります。優先度の高いものから1つずつ進めてください。`;
    }
    if (taskKey === 'summarize_market' && context.市場) {
        return `現在のドル円は ${context.市場.ドル円}（基準日 ${context.市場.基準日}）です。円安のときは外貨建て資産の円換算額が増え、円高では逆に目減りします。ただし長期の積立では為替の影響は平準化されやすいため、短期の変動で方針を変えないことが大切です。`;
    }
    return `AIアシスタントは現在オフです（設定から有効にできます）。\n\n${stageAdvice}\n\nご質問の内容は「教科書」の用語集や「タスク管理」画面で確認できます。`;
}

// --- 3b. Gemini (BYOK) ---
async function callGemini(prompt, apiKey, timeoutMs = 20000) {
    if (!apiKey) throw new Error('APIキーが未設定です');
    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(apiKey)}`;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
        const res = await fetch(url, {
            method: 'POST',
            signal: ctrl.signal,
            credentials: 'omit',
            referrerPolicy: 'no-referrer',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                contents: [{ parts: [{ text: prompt }] }],
                generationConfig: { temperature: 0.4, maxOutputTokens: 800 },
                safetySettings: []
            })
        });
        if (!res.ok) {
            const detail = res.status === 429 ? '無料枠の上限に達した可能性があります。時間をおいて再試行してください。'
                : res.status === 400 || res.status === 403 ? 'APIキーが無効な可能性があります。'
                    : `HTTP ${res.status}`;
            throw new Error(detail);
        }
        const json = await res.json();
        const text = json && json.candidates && json.candidates[0] && json.candidates[0].content
            && json.candidates[0].content.parts && json.candidates[0].content.parts[0]
            && json.candidates[0].content.parts[0].text;
        if (typeof text !== 'string' || !text.trim()) throw new Error('応答が空でした');
        return text.trim();
    } finally { clearTimeout(timer); }
}

// --- 3c. WebLLM (ブラウザ内) ---
let webllmEngine = null;
let webllmLoading = null;

async function loadWebLLM(modelId, onProgress) {
    if (webllmEngine && webllmEngine.__modelId === modelId) return webllmEngine;
    if (webllmLoading) return webllmLoading;
    webllmLoading = (async () => {
        if (typeof navigator === 'undefined' || !navigator.gpu) {
            throw new Error('このブラウザは WebGPU に対応していません（Chrome/Edge の最新版をお試しください）。');
        }
        const mod = await import('https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.79/+esm');
        const engine = await mod.CreateMLCEngine(modelId, {
            initProgressCallback: (p) => { if (onProgress) onProgress(p.text || '', p.progress || 0); }
        });
        engine.__modelId = modelId;
        webllmEngine = engine;
        return engine;
    })();
    try { return await webllmLoading; } finally { webllmLoading = null; }
}

async function callWebLLM(prompt, modelId, onProgress) {
    const engine = await loadWebLLM(modelId, onProgress);
    const reply = await engine.chat.completions.create({
        messages: [{ role: 'user', content: prompt }],
        temperature: 0.4,
        max_tokens: 600
    });
    const text = reply && reply.choices && reply.choices[0] && reply.choices[0].message && reply.choices[0].message.content;
    if (typeof text !== 'string' || !text.trim()) throw new Error('応答が空でした');
    return text.trim();
}


/* ==================== 4. 統合エントリポイント ==================== */

/**
 * AIに問い合わせる。プロバイダに応じて経路を切り替え、失敗時は決定的応答にフォールバック。
 * @returns {Promise<{text, source, error}>}
 */
async function askAI(taskKey, userMessage, deps, onProgress) {
    const state = deps.state;
    const health = deps.health;
    const plan = deps.plan;
    const market = deps.market;
    const provider = aiSettings.provider;

    // 外部送信は匿名化、ローカルは詳細を渡す
    const context = provider === 'webllm'
        ? buildLocalContext(state, health, plan, market)
        : buildAIContext(state, health, plan, market);

    if (provider === 'off') {
        return { text: deterministicAnswer(taskKey, userMessage, context), source: 'rules' };
    }

    const prompt = buildPrompt(taskKey, userMessage, context);
    try {
        if (provider === 'gemini') {
            if (!aiSettings.consentExternal) throw new Error('外部送信への同意が必要です（設定画面で確認してください）。');
            const text = await callGemini(prompt, aiSettings.geminiKey);
            return { text, source: 'gemini' };
        }
        if (provider === 'webllm') {
            const text = await callWebLLM(prompt, aiSettings.webllmModel, onProgress);
            return { text, source: 'webllm' };
        }
    } catch (e) {
        return {
            text: deterministicAnswer(taskKey, userMessage, context),
            source: 'rules',
            error: e && e.message ? e.message : String(e)
        };
    }
    return { text: deterministicAnswer(taskKey, userMessage, context), source: 'rules' };
}

/* ==================== EXPORTS ==================== */
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        AI_DEFAULTS, AI_MODELS, SYSTEM_PROMPT,
        ageBand, debtDescriptor, buildAIContext, buildLocalContext, buildPrompt,
        deterministicAnswer, askAI, loadAISettings, saveAISettings
    };
}
if (typeof window !== 'undefined') {
    window.LWAI = {
        aiSettings, askAI, saveAISettings, loadAISettings,
        buildAIContext, buildLocalContext, deterministicAnswer,
        AI_MODELS, AI_DEFAULTS
    };
}
