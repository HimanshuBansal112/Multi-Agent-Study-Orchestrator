const BACKEND_BASE = 'http://127.0.0.1:8080';
const BACKEND_URL = `${BACKEND_BASE}/chat`;
const AGENT_NAMES = ['Orchestrator', 'Notes_Agent', 'Question_Maker_Agent', 'Explainer_Agent'];
const BLOCK_SELECTOR = '#chat-container .message-row, #chat-container .directive-row, #chat-container .system-badge-row, #chat-container .thinking-dropdown';
const BOUNDARY_RE = /^(?:Orchestrator ->|System -> Orchestrator:|\[[A-Za-z0-9_]+ (?:Thinking:|is running tool:|tool failed:|finished running tool\.?|finished processing\.?)|Error occurred during (?:execution|retry):)/i;
const RETRY_ICON_SVG = '<svg viewBox="0 0 24 24"><path d="M17.65 6.35C16.2 4.9 14.21 4 12 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08c-.82 2.33-3.04 4-5.65 4-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z"/></svg>';

let currentThreadId = '';
let activeController = null;
let lastRunningAgent = undefined;
let streamSeq = 0;
let savedThreads = [];
let savedThreadsTotal = 0;

window.addEventListener('DOMContentLoaded', () => {
    startNewThread();
    checkBackendConnection();
    loadThreads();

    document.getElementById('chat-input').addEventListener('input', function() {
        const btn = document.getElementById('send-btn');
        if (activeController) {
            btn.disabled = true;
            return;
        }
        btn.disabled = this.value.trim().length === 0;
    });
});

document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
        checkBackendConnection();
    }
});

function generateThreadId() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${pad(d.getMonth()+1)}${pad(d.getDate())}${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function startNewThread() {
    if (activeController) {
        const prevController = activeController;
        activeController = null;
        prevController.abort();
    }

    currentThreadId = generateThreadId();
    const container = document.getElementById('chat-container');
    container.innerHTML = '';

    stopStreamingState();
    setAgentRunningState(null);
    updateThreadDropdown();
}

function updateThreadDropdown() {
    const selectEl = document.getElementById('thread-select');
    const countEl = document.getElementById('thread-count');
    if (countEl) {
        countEl.textContent = String(savedThreadsTotal);
    }
    if (!selectEl) return;

    selectEl.innerHTML = '';
    const fragment = document.createDocumentFragment();
    const hasCurrentInSaved = savedThreads.some(t => t.thread_id === currentThreadId);

    if (currentThreadId && !hasCurrentInSaved) {
        const currentOpt = document.createElement('option');
        currentOpt.value = currentThreadId;
        currentOpt.textContent = `${currentThreadId} (new)`;
        fragment.appendChild(currentOpt);
    }

    for (let i = 0; i < savedThreads.length; i++) {
        const t = savedThreads[i];
        const opt = document.createElement('option');
        opt.value = t.thread_id;
        opt.textContent = `${t.thread_id} (${t.message_count})`;
        if (t.preview) {
            opt.title = t.preview;
        }
        fragment.appendChild(opt);
    }

    selectEl.appendChild(fragment);
    if (currentThreadId) {
        selectEl.value = currentThreadId;
    }
}

function handleThreadSelect(threadId) {
    if (!threadId) return;
    const isSaved = savedThreads.some(t => t.thread_id === threadId);
    if (!isSaved) {
        currentThreadId = threadId;
        return;
    }
    return selectThread(threadId);
}

async function loadThreads() {
    try {
        const res = await fetch(`${BACKEND_BASE}/threads`);
        if (!res.ok) return;
        const data = await res.json();
        savedThreads = Array.isArray(data.threads) ? data.threads : [];
        savedThreadsTotal = typeof data.total === 'number' ? data.total : savedThreads.length;
        updateThreadDropdown();
    } catch (e) {
        console.error('Error loading threads: ', e);
    }
}

function renderThreadMessagesHtml(messages) {
    let html = '';
    for (let i = 0; i < messages.length; i++) {
        const msg = messages[i];
        const contentHtml = escapeHtml(msg.content || '').replace(/\n/g, '<br>');

        if (msg.kind === 'human') {
            const editBtnHtml = `
                <div class="message-meta">
                    <button class="action-btn edit-btn" onclick="triggerEdit(this)">
                        <svg viewBox="0 0 24 24"><path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04c.39-.39.39-1.02 0-1.41l-2.34-2.34c-.39-.39-1.02-.39-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/></svg>
                        Edit
                    </button>
                </div>
            `;
            html += `
                <div class="message-row human">
                    <div class="message-bubble">${contentHtml}</div>
                    ${editBtnHtml}
                </div>
            `;
        } else if (msg.kind === 'directive') {
            const target = msg.target || 'Worker';
            html += `
                <div class="directive-row">
                    <div class="directive-header">
                        <span>Orchestrator ➜ ${escapeHtml(target)}</span>
                        <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                            ${RETRY_ICON_SVG}
                            Retry
                        </button>
                    </div>
                    <div class="directive-content">"${contentHtml}"</div>
                </div>
            `;
        } else if (msg.kind === 'agent') {
            const speaker = msg.speaker || 'Agent';
            html += `
                <div class="message-row ai">
                    <div class="message-bubble" style="background: rgba(30, 41, 59, 0.45); border-color: rgba(255, 255, 255, 0.04);">
                        <div class="agent-output-header" style="font-size: 11px; text-transform: uppercase; font-weight: 700; color: var(--info); margin-bottom: 6px; letter-spacing: 0.5px;">${escapeHtml(speaker)} Output</div>
                        <div class="message-body">${contentHtml}</div>
                    </div>
                    <div class="message-meta">
                        <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                            ${RETRY_ICON_SVG}
                            Retry
                        </button>
                    </div>
                </div>
                <div class="system-badge-row">
                    <div class="system-badge success">
                        <span>✔</span>
                        <span>${escapeHtml(speaker)} finished execution.</span>
                    </div>
                </div>
            `;
        } else if (msg.kind === 'orchestrator') {
            html += `
                <div class="message-row ai">
                    <div class="message-bubble">
                        <div class="orchestrator-output-header" style="font-size: 11px; text-transform: uppercase; font-weight: 700; color: var(--primary); margin-bottom: 6px; letter-spacing: 0.5px;">Orchestrator -> User</div>
                        <div class="message-body">${contentHtml}</div>
                    </div>
                    <div class="message-meta">
                        <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                            ${RETRY_ICON_SVG}
                            Retry
                        </button>
                    </div>
                </div>
            `;
        } else if (msg.kind === 'thinking') {
            const speaker = msg.speaker || 'Agent';
            html += `
                <details class="thinking-dropdown">
                    <summary>${escapeHtml(speaker)} Reasoning Process</summary>
                    <div class="thinking-content">${escapeHtml(msg.content || '')}</div>
                </details>
            `;
        } else if (msg.kind === 'tool') {
            const speaker = msg.speaker || 'Agent';
            html += `
                <div class="system-badge-row">
                    <div class="system-badge success">
                        <span>✔</span>
                        <span>${escapeHtml(speaker)} ran tool: <strong>${escapeHtml(msg.content || '')}</strong></span>
                    </div>
                </div>
            `;
        } else if (msg.kind === 'tool_error') {
            const speaker = msg.speaker || 'Agent';
            html += `
                <div class="system-badge-row">
                    <div class="system-badge error">
                        <span>✖</span>
                        <span>${escapeHtml(speaker)} tool failed: <strong>${escapeHtml(msg.content || '')}</strong></span>
                    </div>
                </div>
            `;
        } else {
            html += `
                <div class="system-badge-row">
                    <div class="system-badge">
                        <span>${contentHtml}</span>
                    </div>
                </div>
            `;
        }
    }
    return html;
}

async function selectThread(threadId) {
    if (!threadId) return;
    const chatContainer = document.getElementById('chat-container');
    if (threadId === currentThreadId && chatContainer.children.length > 0) return;

    if (activeController) {
        const prevController = activeController;
        activeController = null;
        prevController.abort();
    }

    currentThreadId = threadId;
    chatContainer.innerHTML = '';
    stopStreamingState();
    setAgentRunningState(null);
    updateThreadDropdown();

    try {
        const res = await fetch(`${BACKEND_BASE}/threads/${encodeURIComponent(threadId)}`);
        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }
        const data = await res.json();
        if (threadId !== currentThreadId) return;

        const messages = Array.isArray(data.messages) ? data.messages : [];
        chatContainer.innerHTML = renderThreadMessagesHtml(messages);
        chatContainer.scrollTop = chatContainer.scrollHeight;
        await fetchAndAssignCheckpoints(threadId);
    } catch (e) {
        if (threadId !== currentThreadId) return;
        console.error('Error loading thread messages: ', e);
        chatContainer.innerHTML = `
            <div class="system-badge-row">
                <div class="system-badge" style="background: rgba(239, 68, 68, 0.08); border-color: rgba(239, 68, 68, 0.2); color: #ef4444;">
                    <span>✖ Error: Failed to load thread ${escapeHtml(threadId)}.</span>
                </div>
            </div>
        `;
    }
}

async function checkBackendConnection() {
    const dot = document.getElementById('status-dot');
    const text = document.getElementById('status-text');
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2000);
    try {
        const res = await fetch(`${BACKEND_BASE}/checkpoints?thread_id=ping`, {
            method: 'GET',
            signal: controller.signal
        });
        if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
        }
        dot.className = 'status-dot';
        text.innerText = 'Connected';
    } catch (e) {
        dot.className = 'status-dot disconnected';
        text.innerText = 'Disconnected';
    } finally {
        clearTimeout(timeoutId);
    }
}

setInterval(() => {
    if (!document.hidden) {
        checkBackendConnection();
    }
}, 10000);

function autoGrow(element) {
    element.style.height = '20px';
    element.style.height = Math.min(element.scrollHeight, 200) + 'px';
}

function handleKeyPress(e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendMessage();
    }
}

function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function getMessageText(content) {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
        let text = '';
        content.forEach(item => {
            if (typeof item === 'string') text += item;
            else if (item && typeof item === 'object') {
                if (item.type === 'thinking' || item.type === 'reasoning') return;
                if (item.text) text += item.text;
                else if (item.content) text += item.content;
            }
        });
        return text;
    }
    return String(content);
}

function setAgentRunningState(runningAgent) {
    if (runningAgent === lastRunningAgent) return;
    lastRunningAgent = runningAgent;
    for (let i = 0; i < AGENT_NAMES.length; i++) {
        const agent = AGENT_NAMES[i];
        const badge = document.getElementById(`badge-${agent}`);
        if (badge) {
            badge.style.display = (agent === runningAgent) ? 'inline-flex' : 'none';
        }
    }
}

function isNearBottom(el, threshold = 120) {
    return el.scrollHeight - el.scrollTop - el.clientHeight <= threshold;
}

function parseStreamBlocks(streamText, isStreaming = true) {
    const lines = streamText.split('\n');
    const blocks = [];
    let activeRunningAgent = 'Orchestrator';

    const hasLaterQuoteAfter = (startIdx) => {
        for (let k = startIdx; k < lines.length; k++) {
            const kl = lines[k].trim();
            if (BOUNDARY_RE.test(kl)) break;
            if (kl.endsWith('"')) return true;
        }
        return false;
    };

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (!line || !line.trim()) continue;

        const trimmedLine = line.trim();

        let match = trimmedLine.match(/^Orchestrator -> You:\s*(.*)$/i);
        if (match) {
            activeRunningAgent = null;
            const remaining = i + 1 < lines.length ? '\n' + lines.slice(i + 1).join('\n') : '';
            const contentText = match[1] + remaining;
            const cursor = isStreaming ? '<span class="typing-cursor"></span>' : '';
            const bodyHtml = `${escapeHtml(contentText).replace(/\n/g, '<br>')}${cursor}`;
            blocks.push({
                kind: 'orchestrator',
                headerText: 'Orchestrator -> User',
                bodyHtml,
                sig: `orch\0${isStreaming ? 1 : 0}\0${contentText}`,
                html: `
                    <div class="message-row ai">
                        <div class="message-bubble">
                            <div class="orchestrator-output-header" style="font-size: 11px; text-transform: uppercase; font-weight: 700; color: var(--primary); margin-bottom: 6px; letter-spacing: 0.5px;">Orchestrator -> User</div>
                            <div class="message-body">${bodyHtml}</div>
                        </div>
                        <div class="message-meta">
                            <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                                ${RETRY_ICON_SVG}
                                Retry
                            </button>
                        </div>
                    </div>
                `
            });
            break;
        }

        match = trimmedLine.match(/^Orchestrator -> ([A-Za-z0-9_]+):\s*(.*)$/i);
        if (match) {
            const target = match[1];
            const rawRest = match[2];
            let content = rawRest;
            activeRunningAgent = target;

            let closed = true;
            if (rawRest.startsWith('"')) {
                if (rawRest.length >= 2 && rawRest.endsWith('"') && !hasLaterQuoteAfter(i + 1)) {
                    content = rawRest.slice(1, -1);
                    closed = true;
                } else {
                    closed = false;
                    const parts = [rawRest.slice(1)];
                    let nextI = i + 1;
                    for (let j = i + 1; j < lines.length; j++) {
                        const l = lines[j];
                        if (BOUNDARY_RE.test(l.trim())) break;
                        nextI = j + 1;
                        const trimmedEnd = l.trimEnd();
                        if (trimmedEnd.endsWith('"') && !hasLaterQuoteAfter(j + 1)) {
                            parts.push(trimmedEnd.slice(0, -1));
                            closed = true;
                            break;
                        }
                        parts.push(l);
                    }
                    content = parts.join('\n');
                    i = nextI - 1;
                }
            }

            const showCursor = isStreaming && !closed;
            const bodyHtml = showCursor
                ? `"${escapeHtml(content).replace(/\n/g, '<br>')}<span class="typing-cursor"></span>`
                : `"${escapeHtml(content).replace(/\n/g, '<br>')}"`;
            blocks.push({
                kind: 'directive',
                target,
                bodyHtml,
                sig: `dir\0${target}\0${closed ? 1 : 0}\0${showCursor ? 1 : 0}\0${content}`,
                html: `
                    <div class="directive-row">
                        <div class="directive-header">
                            <span>Orchestrator ➜ ${escapeHtml(target)}</span>
                            <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                                ${RETRY_ICON_SVG}
                                Retry
                            </button>
                        </div>
                        <div class="directive-content">${bodyHtml}</div>
                    </div>
                `
            });
            continue;
        }

        match = trimmedLine.match(/^System -> Orchestrator:\s*(.*)$/i);
        if (match) {
            const sysText = match[1];
            activeRunningAgent = 'Orchestrator';
            blocks.push({
                kind: 'badge',
                sig: `sys\0${sysText}`,
                html: `
                    <div class="system-badge-row">
                        <div class="system-badge">
                            <span>${escapeHtml(sysText)}</span>
                        </div>
                    </div>
                `
            });
            continue;
        }

        match = trimmedLine.match(/^\[([A-Za-z0-9_]+) is running tool: (.*?)\]/i);
        if (match) {
            const agent = match[1];
            const tool = match[2].replace(/\.\.\./g, '');
            activeRunningAgent = agent;
            blocks.push({
                kind: 'badge',
                toolAgent: agent,
                toolName: tool,
                failed: false,
                sig: `tool\0${agent}\0${tool}`,
                html: `
                    <div class="system-badge-row">
                        <div class="system-badge success">
                            <span>✔</span>
                            <span>${escapeHtml(agent)} ran tool: <strong>${escapeHtml(tool)}</strong></span>
                        </div>
                    </div>
                `
            });
            continue;
        }

        match = trimmedLine.match(/^\[([A-Za-z0-9_]+) tool failed:\s*(.*?)\]/i);
        if (match) {
            const agent = match[1];
            const tool = match[2].trim();
            activeRunningAgent = agent;
            const failedHtml = `
                <div class="system-badge-row">
                    <div class="system-badge error">
                        <span>✖</span>
                        <span>${escapeHtml(agent)} tool failed: <strong>${escapeHtml(tool)}</strong></span>
                    </div>
                </div>
            `;
            let matched = false;
            for (let k = blocks.length - 1; k >= 0; k--) {
                const b = blocks[k];
                if (b.toolAgent === agent && b.toolName === tool && !b.failed) {
                    b.failed = true;
                    b.sig = `tool_err\0${agent}\0${tool}`;
                    b.html = failedHtml;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                blocks.push({
                    kind: 'badge',
                    toolAgent: agent,
                    toolName: tool,
                    failed: true,
                    sig: `tool_err\0${agent}\0${tool}`,
                    html: failedHtml
                });
            }
            continue;
        }

        match = trimmedLine.match(/^\[([A-Za-z0-9_]+) finished running tool\.?\]/i);
        if (match) {
            continue;
        }

        match = trimmedLine.match(/^\[([A-Za-z0-9_]+) finished processing\.?\]/i);
        if (match) {
            const agent = match[1];
            activeRunningAgent = 'Orchestrator';
            blocks.push({
                kind: 'badge',
                sig: `done\0${agent}`,
                html: `
                    <div class="system-badge-row">
                        <div class="system-badge success">
                            <span>✔</span>
                            <span>${escapeHtml(agent)} finished execution.</span>
                        </div>
                    </div>
                `
            });
            continue;
        }

        match = line.match(/^\[([A-Za-z0-9_]+) Thinking:\s*(.*)$/i);
        if (match) {
            const agent = match[1];
            activeRunningAgent = agent;
            const thinkingParts = [match[2]];

            let nextIndex = i + 1;
            let closed = false;

            if (thinkingParts[0].endsWith(']')) {
                thinkingParts[0] = thinkingParts[0].slice(0, -1);
                closed = true;
            } else {
                for (let j = i + 1; j < lines.length; j++) {
                    const l = lines[j];
                    nextIndex = j + 1;
                    if (l.endsWith(']')) {
                        const piece = l.slice(0, -1);
                        if (piece) thinkingParts.push(piece);
                        closed = true;
                        break;
                    }
                    thinkingParts.push(l);
                }
            }

            const thinkingContent = thinkingParts.join('\n');
            const showCursor = isStreaming && !closed;
            const bodyHtml = `${escapeHtml(thinkingContent)}${showCursor ? '<span class="typing-cursor"></span>' : ''}`;
            blocks.push({
                kind: 'thinking',
                agent,
                bodyHtml,
                sig: `think\0${agent}\0${closed ? 1 : 0}\0${showCursor ? 1 : 0}\0${thinkingContent}`,
                html: `
                    <details class="thinking-dropdown">
                        <summary>${escapeHtml(agent)} Reasoning Process</summary>
                        <div class="thinking-content">${bodyHtml}</div>
                    </details>
                `
            });

            i = nextIndex - 1;
            continue;
        }

        match = trimmedLine.match(/^Error occurred during (?:execution|retry):\s*(.*)$/i);
        if (match) {
            activeRunningAgent = null;
            const remaining = i + 1 < lines.length ? '\n' + lines.slice(i + 1).join('\n') : '';
            const errDetails = match[1] + remaining;
            blocks.push({
                kind: 'error',
                sig: `err\0${errDetails}`,
                html: `
                    <div class="system-badge-row" style="flex-direction: column; align-items: flex-start; gap: 8px; width: 100%;">
                        <div class="system-badge" style="background: rgba(239, 68, 68, 0.08); border-color: rgba(239, 68, 68, 0.2); color: #ef4444; max-width: 100%; word-break: break-word; padding: 12px 16px; border-radius: 8px; font-size: 13px; line-height: 1.5; text-align: left; display: block; width: 100%;">
                            <strong>✖ System Error:</strong> ${escapeHtml(errDetails).replace(/\n/g, '<br>')}
                        </div>
                        <div class="message-meta" style="margin-left: 0; padding-left: 0;">
                            <button class="action-btn retry-btn" onclick="triggerRetry(this)" style="color: #ef4444;">
                                ${RETRY_ICON_SVG}
                                Retry
                            </button>
                        </div>
                    </div>
                `
            });
            break;
        }

        let sender = 'Notes_Agent';
        if (activeRunningAgent && activeRunningAgent !== 'Orchestrator') {
            sender = activeRunningAgent;
        } else {
            for (let k = i; k >= 0; k--) {
                const m = lines[k].match(/^\[([A-Za-z0-9_]+) Thinking:/i);
                if (m) {
                    sender = m[1];
                    break;
                }
            }
        }
        activeRunningAgent = sender;

        const agentParts = [line];
        let nextI = i + 1;
        for (let j = i + 1; j < lines.length; j++) {
            const l = lines[j];
            if (BOUNDARY_RE.test(l.trim())) {
                nextI = j;
                break;
            }
            agentParts.push(l);
            nextI = j + 1;
        }

        const agentContent = agentParts.join('\n');
        const showCursor = isStreaming && nextI >= lines.length;
        const bodyHtml = `${escapeHtml(agentContent).replace(/\n/g, '<br>')}${showCursor ? '<span class="typing-cursor"></span>' : ''}`;
        blocks.push({
            kind: 'agent',
            headerText: `${sender} Output`,
            bodyHtml,
            sig: `agent\0${sender}\0${showCursor ? 1 : 0}\0${agentContent}`,
            html: `
                <div class="message-row ai">
                    <div class="message-bubble" style="background: rgba(30, 41, 59, 0.45); border-color: rgba(255, 255, 255, 0.04);">
                        <div class="agent-output-header" style="font-size: 11px; text-transform: uppercase; font-weight: 700; color: var(--info); margin-bottom: 6px; letter-spacing: 0.5px;">${escapeHtml(sender)} Output</div>
                        <div class="message-body">${bodyHtml}</div>
                    </div>
                    <div class="message-meta">
                        <button class="action-btn retry-btn" onclick="triggerRetry(this)">
                            ${RETRY_ICON_SVG}
                            Retry
                        </button>
                    </div>
                </div>
            `
        });
        i = nextI - 1;
    }

    return { blocks, activeRunningAgent };
}

function renderParsedStream(streamText, isStreaming = true) {
    const { blocks, activeRunningAgent } = parseStreamBlocks(streamText, isStreaming);
    setAgentRunningState(isStreaming ? activeRunningAgent : null);
    return blocks.map(b => b.html).join('');
}

function createBlockElement(block) {
    const temp = document.createElement('div');
    temp.innerHTML = block.html.trim();
    const el = temp.firstElementChild;
    if (el) {
        el.dataset.blockKind = block.kind;
        el.dataset.blockSig = block.sig;
    }
    return el;
}

function renderStreamInto(container, streamText, isStreaming) {
    const { blocks, activeRunningAgent } = parseStreamBlocks(streamText, isStreaming);
    setAgentRunningState(isStreaming ? activeRunningAgent : null);

    const existingNodes = container.children;
    for (let i = 0; i < blocks.length; i++) {
        const block = blocks[i];
        const existing = existingNodes[i];

        if (existing) {
            if (existing.dataset.blockSig === block.sig) {
                continue;
            }
            if (block.kind === 'thinking' && existing.dataset.blockKind === 'thinking') {
                const summaryEl = existing.querySelector('summary');
                const contentEl = existing.querySelector('.thinking-content');
                if (summaryEl && contentEl) {
                    const newSummary = `${block.agent} Reasoning Process`;
                    if (summaryEl.textContent !== newSummary) {
                        summaryEl.textContent = newSummary;
                    }
                    contentEl.innerHTML = block.bodyHtml;
                    existing.dataset.blockSig = block.sig;
                    continue;
                }
            }
            if (block.kind === 'directive' && existing.dataset.blockKind === 'directive') {
                const headerSpan = existing.querySelector('.directive-header > span');
                const contentEl = existing.querySelector('.directive-content');
                if (headerSpan && contentEl) {
                    const newHeader = `Orchestrator ➜ ${block.target}`;
                    if (headerSpan.textContent !== newHeader) {
                        headerSpan.textContent = newHeader;
                    }
                    contentEl.innerHTML = block.bodyHtml;
                    existing.dataset.blockSig = block.sig;
                    continue;
                }
            }
            if ((block.kind === 'orchestrator' || block.kind === 'agent') && existing.dataset.blockKind === block.kind) {
                const headerSelector = block.kind === 'orchestrator' ? '.orchestrator-output-header' : '.agent-output-header';
                const headerEl = existing.querySelector(headerSelector);
                const bodyEl = existing.querySelector('.message-body');
                if (bodyEl) {
                    if (headerEl && headerEl.textContent !== block.headerText) {
                        headerEl.textContent = block.headerText;
                    }
                    bodyEl.innerHTML = block.bodyHtml;
                    existing.dataset.blockSig = block.sig;
                    continue;
                }
            }

            const nextEl = createBlockElement(block);
            if (nextEl) {
                container.replaceChild(nextEl, existing);
            }
        } else {
            const nextEl = createBlockElement(block);
            if (nextEl) {
                container.appendChild(nextEl);
            }
        }
    }

    while (container.children.length > blocks.length) {
        container.removeChild(container.lastElementChild);
    }
}

async function runStream(url, fetchOptions, errorMessage) {
    const controller = new AbortController();
    const requestThreadId = currentThreadId;
    activeController = controller;
    startStreamingState();
    setAgentRunningState('Orchestrator');

    const chatContainer = document.getElementById('chat-container');
    const activeStreamDiv = document.createElement('div');
    activeStreamDiv.id = `active-stream-${Date.now()}-${++streamSeq}`;
    activeStreamDiv.style.cssText = 'width:100%; display: flex; flex-direction: column; gap:16px;';
    chatContainer.appendChild(activeStreamDiv);

    let accumulatedText = '';
    let rafId = null;

    const flushRender = (isStreaming, forceScroll = false) => {
        if (requestThreadId !== currentThreadId) return;
        const shouldStick = forceScroll || isNearBottom(chatContainer);
        renderStreamInto(activeStreamDiv, accumulatedText, isStreaming);
        if (shouldStick) {
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }
    };

    try {
        const response = await fetch(url, { ...fetchOptions, signal: controller.signal });
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        if (!response.body) {
            throw new Error('Response body is empty');
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            accumulatedText += decoder.decode(value, { stream: true });
            if (rafId === null) {
                rafId = requestAnimationFrame(() => {
                    rafId = null;
                    flushRender(true);
                });
            }
        }

        accumulatedText += decoder.decode();
        if (rafId !== null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
        flushRender(false);
    } catch (err) {
        if (rafId !== null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
        if (err.name !== 'AbortError' && requestThreadId === currentThreadId) {
            if (accumulatedText) {
                flushRender(false);
            }
            const shouldStick = isNearBottom(chatContainer);
            activeStreamDiv.insertAdjacentHTML('beforeend', `
                <div class="system-badge-row">
                    <div class="system-badge" style="background: rgba(239, 68, 68, 0.08); border-color: rgba(239, 68, 68, 0.2); color: #ef4444;">
                        <span>✖ Error: ${escapeHtml(errorMessage)}</span>
                    </div>
                </div>
            `);
            if (shouldStick) {
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
        }
    } finally {
        if (rafId !== null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
        if (activeController === controller) {
            activeController = null;
            stopStreamingState();
            setAgentRunningState(null);
        }
        if (requestThreadId === currentThreadId) {
            await fetchAndAssignCheckpoints(requestThreadId);
            await loadThreads();
        }
    }
}

async function sendMessage(overrideQuery) {
    if (activeController) return;

    const inputField = document.getElementById('chat-input');
    const isManualSend = typeof overrideQuery !== 'string';
    const query = (isManualSend ? inputField.value : overrideQuery).trim();
    if (!query) return;

    if (isManualSend) {
        inputField.value = '';
        inputField.style.height = '20px';
        document.getElementById('send-btn').disabled = true;
    }

    const chatContainer = document.getElementById('chat-container');
    const isFirstMessage = chatContainer.querySelectorAll('.message-row.human').length === 0;
    const editBtnHtml = isFirstMessage ? '' : `
        <div class="message-meta">
            <button class="action-btn edit-btn" onclick="triggerEdit(this)">
                <svg viewBox="0 0 24 24"><path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04c.39-.39.39-1.02 0-1.41l-2.34-2.34c-.39-.39-1.02-.39-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/></svg>
                Edit
            </button>
        </div>
    `;

    const humanRowHtml = `
        <div class="message-row human">
            <div class="message-bubble">
                ${escapeHtml(query).replace(/\n/g, '<br>')}
            </div>
            ${editBtnHtml}
        </div>
    `;
    chatContainer.insertAdjacentHTML('beforeend', humanRowHtml);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    await runStream(
        BACKEND_URL,
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query, thread_id: currentThreadId })
        },
        'Failed to connect to server stream.'
    );
}

function startStreamingState() {
    const btn = document.getElementById('send-btn');
    btn.disabled = true;
}

function stopStreamingState() {
    const btn = document.getElementById('send-btn');
    const inputField = document.getElementById('chat-input');
    btn.disabled = inputField.value.trim().length === 0;
}

async function fetchAndAssignCheckpoints(expectedThreadId = currentThreadId) {
    try {
        const response = await fetch(`${BACKEND_BASE}/checkpoints?thread_id=${encodeURIComponent(expectedThreadId)}`);
        if (!response.ok || expectedThreadId !== currentThreadId) return;
        const checkpoints = await response.json();
        if (!Array.isArray(checkpoints) || expectedThreadId !== currentThreadId) return;

        const bubbles = Array.from(document.querySelectorAll(BLOCK_SELECTOR));

        let checkpointPtr = checkpoints.length - 1;
        const firstHumanBubble = bubbles.find(b => b.classList.contains('human'));
        let currentIdx = null;

        for (let i = bubbles.length - 1; i >= 0; i--) {
            const bubble = bubbles[i];

            if (bubble.classList.contains('human')) {
                while (checkpointPtr >= 0) {
                    const cp = checkpoints[checkpointPtr];
                    const nextNode = Array.isArray(cp.next_node) ? cp.next_node : [];
                    if (nextNode.includes('__start__')) {
                        currentIdx = cp.idx;
                        bubble.setAttribute('data-idx', currentIdx);

                        if (bubble === firstHumanBubble) {
                            const editBtn = bubble.querySelector('.edit-btn');
                            if (editBtn) editBtn.remove();
                        }
                        checkpointPtr--;
                        break;
                    }
                    checkpointPtr--;
                }
            } else if (bubble.classList.contains('directive-row')) {
                while (checkpointPtr >= 0) {
                    const cp = checkpoints[checkpointPtr];
                    const nextCp = checkpoints[checkpointPtr + 1];
                    const nextNode = Array.isArray(cp.next_node) ? cp.next_node : [];
                    if (nextNode.includes('Orchestrator_Manager') && nextCp && nextCp.current_worker && nextCp.current_worker !== 'FINISH') {
                        currentIdx = cp.idx;
                        bubble.setAttribute('data-idx', currentIdx);
                        checkpointPtr--;
                        break;
                    }
                    checkpointPtr--;
                }
            } else if (bubble.classList.contains('ai')) {
                const isFinal = bubble.querySelector('.orchestrator-output-header') !== null;

                if (isFinal) {
                    while (checkpointPtr >= 0) {
                        const cp = checkpoints[checkpointPtr];
                        const nextCp = checkpoints[checkpointPtr + 1];
                        const nextNode = Array.isArray(cp.next_node) ? cp.next_node : [];
                        if (nextNode.includes('Orchestrator_Manager') && (!nextCp || nextCp.current_worker === 'FINISH')) {
                            currentIdx = cp.idx;
                            bubble.setAttribute('data-idx', currentIdx);
                            checkpointPtr--;
                            break;
                        }
                        checkpointPtr--;
                    }
                } else {
                    while (checkpointPtr >= 0) {
                        const cp = checkpoints[checkpointPtr];
                        const nextNode = Array.isArray(cp.next_node) ? cp.next_node : [];
                        const isSubAgent = nextNode.some(node => node === 'Notes_Agent' || node === 'Question_Maker_Agent' || node === 'Explainer_Agent');
                        if (isSubAgent) {
                            currentIdx = cp.idx;
                            bubble.setAttribute('data-idx', currentIdx);
                            checkpointPtr--;
                            break;
                        }
                        checkpointPtr--;
                    }
                }
            } else if (bubble.classList.contains('thinking-dropdown') || bubble.classList.contains('system-badge-row')) {
                if (currentIdx !== null) {
                    bubble.setAttribute('data-idx', currentIdx);
                }
            }
        }

        // Trailing system badges/dropdowns (e.g. a final System Error row) sit after
        // the last matched bubble, so inherit the preceding bubble's checkpoint idx.
        let lastAssignedIdx = null;
        for (let i = 0; i < bubbles.length; i++) {
            const bubble = bubbles[i];
            const idxAttr = bubble.getAttribute('data-idx');
            if (idxAttr !== null) {
                lastAssignedIdx = idxAttr;
            } else if (lastAssignedIdx !== null && (bubble.classList.contains('thinking-dropdown') || bubble.classList.contains('system-badge-row'))) {
                bubble.setAttribute('data-idx', lastAssignedIdx);
            }
        }
    } catch (e) {
        console.error('Error matching checkpoints: ', e);
    }
}

function rollbackUI(idx) {
    const chatContainer = document.getElementById('chat-container');
    const elements = Array.from(chatContainer.querySelectorAll(BLOCK_SELECTOR));

    let startDeleting = false;

    for (let i = 0; i < elements.length; i++) {
        const el = elements[i];
        const val = parseInt(el.getAttribute('data-idx'), 10);
        if (!startDeleting && !isNaN(val) && val >= idx) {
            startDeleting = true;
        }
        if (startDeleting) {
            el.remove();
        }
    }

    chatContainer.querySelectorAll('[id^="active-stream-"]').forEach(wrapper => {
        if (wrapper.children.length === 0) {
            wrapper.remove();
        }
    });
}

async function triggerRetry(btn) {
    if (activeController) return;

    const bubble = btn.closest('.message-row, .directive-row, .system-badge-row');
    if (!bubble) return;
    const idxStr = bubble.getAttribute('data-idx');
    if (idxStr === null || idxStr === undefined) return;
    const idx = parseInt(idxStr, 10);
    if (isNaN(idx)) return;

    rollbackUI(idx);

    const chatContainer = document.getElementById('chat-container');
    chatContainer.scrollTop = chatContainer.scrollHeight;

    await runStream(
        `${BACKEND_BASE}/retry?thread_id=${encodeURIComponent(currentThreadId)}&idx=${encodeURIComponent(idx)}&continue_chat=true`,
        { method: 'POST' },
        'Failed to retry stream execution.'
    );
}

function triggerEdit(btn) {
    if (activeController) return;

    const messageRow = btn.closest('.message-row');
    if (!messageRow) return;
    const idxStr = messageRow.getAttribute('data-idx');
    if (idxStr === null || idxStr === undefined) return;
    const idx = parseInt(idxStr, 10);
    if (isNaN(idx)) return;

    const bubble = messageRow.querySelector('.message-bubble');
    if (!bubble) return;

    if (bubble.dataset.editing === 'true') {
        const existingTextarea = bubble.querySelector('textarea');
        if (existingTextarea) existingTextarea.focus();
        return;
    }

    const originalText = bubble.innerText.trim();
    const originalHTML = bubble.innerHTML;
    bubble.dataset.editing = 'true';
    bubble.dataset.originalHTML = originalHTML;
    bubble.innerHTML = `
        <textarea class="edit-textarea" style="width: 100%; min-height: 60px; background: rgba(0,0,0,0.2); border: 1px solid var(--panel-border); color: #fff; padding: 8px; border-radius: 6px; resize: vertical; outline: none; font-family: inherit; font-size: inherit; line-height: inherit; margin-bottom: 6px;"></textarea>
        <div style="display: flex; gap: 8px; justify-content: flex-end;">
            <button class="action-btn" onclick="saveEdit(${idx}, this)" style="color: var(--success); font-weight:600; padding: 4px 8px; background: rgba(16, 185, 129, 0.1); border-radius: 4px;">Save</button>
            <button class="action-btn" onclick="cancelEdit(this)" style="color: #ef4444; font-weight:600; padding: 4px 8px; background: rgba(239, 68, 68, 0.1); border-radius: 4px;">Cancel</button>
        </div>
    `;
    const textarea = bubble.querySelector('textarea');
    textarea.value = originalText;
    textarea.focus();
}

function cancelEdit(btn) {
    const bubble = btn.closest('.message-bubble');
    if (!bubble || bubble.dataset.editing !== 'true') return;
    bubble.innerHTML = bubble.dataset.originalHTML;
    delete bubble.dataset.originalHTML;
    delete bubble.dataset.editing;
}

async function saveEdit(idx, btn) {
    if (activeController) return;

    const bubble = btn.closest('.message-bubble');
    if (!bubble) return;
    const textarea = bubble.querySelector('textarea');
    if (!textarea) return;
    const newText = textarea.value.trim();
    if (!newText) return;

    const controller = new AbortController();
    const requestThreadId = currentThreadId;
    activeController = controller;
    startStreamingState();

    const actionButtons = bubble.querySelectorAll('button');
    actionButtons.forEach(b => { b.disabled = true; });

    try {
        const response = await fetch(
            `${BACKEND_BASE}/retry?thread_id=${encodeURIComponent(requestThreadId)}&idx=${encodeURIComponent(idx)}&continue_chat=false`,
            {
                method: 'POST',
                signal: controller.signal
            }
        );

        if (!response.ok) {
            throw new Error('Failed to fork graph state configuration.');
        }

        if (requestThreadId !== currentThreadId) return;

        if (activeController === controller) {
            activeController = null;
        }
        rollbackUI(idx);
        await sendMessage(newText);
    } catch (err) {
        if (activeController === controller) {
            activeController = null;
            stopStreamingState();
            setAgentRunningState(null);
        }
        actionButtons.forEach(b => { b.disabled = false; });
        if (err.name !== 'AbortError') {
            console.error(err);
            alert('Failed to edit prompt: ' + err.message);
        }
    }
}
