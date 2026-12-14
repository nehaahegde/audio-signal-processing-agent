// chat.js — AI Chat Page Logic

let chatHistory = [];

document.addEventListener("DOMContentLoaded", () => {
    const chatWindow = document.getElementById("chatWindow");
    const chatInput = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearChatBtn");
    const modelSelect = document.getElementById("modelSelect");
    const pipelineBtn = document.getElementById("pipelineBtn");
    const pipelineTask = document.getElementById("pipelineTask");
    const quickBtns = document.querySelectorAll(".quick-btn");

    // ── Send on Ctrl+Enter ──
    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && e.ctrlKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener("click", sendMessage);
    clearBtn.addEventListener("click", clearChat);

    // ── Quick Questions ──
    quickBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            sendUserMessage(btn.dataset.q);
        });
    });

    // ── Pipeline Builder ──
    pipelineBtn.addEventListener("click", () => {
        const task = pipelineTask.value.trim();
        if (!task) {
            alert("Please describe your audio processing task first.");
            return;
        }
        const pipeMsg = `Generate a complete Python audio processing pipeline for this task:\n${task}`;
        sendUserMessage(pipeMsg);
    });

    // ── Core: Send Message ──
    function sendMessage() {
        const text = chatInput.value.trim();
        if (!text) return;
        chatInput.value = "";
        sendUserMessage(text);
    }

    async function sendUserMessage(text) {
        // Hide welcome
        const welcome = document.getElementById("chatWelcome");
        if (welcome) welcome.style.display = "none";

        // Add user bubble
        appendMessage("user", text);
        chatHistory.push(["user", text]);

        // Show typing indicator
        const typingEl = addTypingIndicator();

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    message: text,
                    history: chatHistory.slice(-12),
                    model_id: modelSelect.value,
                }),
            });

            const data = await res.json();
            typingEl.remove();

            if (!res.ok) {
                appendMessage("ai", "⚠️ Error: " + (data.error || "Request failed"));
            } else {
                const response = data.response || "No response received.";
                appendMessage("ai", response);
                chatHistory.push(["assistant", response]);
            }
        } catch (err) {
            typingEl.remove();
            appendMessage("ai", "⚠️ Network error: " + err.message);
        }

        scrollToBottom();
    }

    // ── Append Message Bubble ──
    function appendMessage(role, content) {
        const msgDiv = document.createElement("div");
        msgDiv.classList.add("chat-msg");

        if (role === "user") {
            msgDiv.classList.add("chat-msg-user");
            msgDiv.innerHTML = `
                <div class="chat-msg-label">👤 You</div>
                <div>${escapeHtml(content)}</div>
            `;
        } else {
            msgDiv.classList.add("chat-msg-ai");
            msgDiv.innerHTML = `
                <div class="chat-msg-label">🤖 WatsonX AI</div>
                <div>${formatAIResponse(content)}</div>
            `;
        }

        chatWindow.appendChild(msgDiv);
        scrollToBottom();
    }

    // ── Typing Indicator ──
    function addTypingIndicator() {
        const typingDiv = document.createElement("div");
        typingDiv.classList.add("chat-typing");
        typingDiv.innerHTML = `
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        `;
        chatWindow.appendChild(typingDiv);
        scrollToBottom();
        return typingDiv;
    }

    // ── Clear Chat ──
    function clearChat() {
        chatHistory = [];
        chatWindow.innerHTML = `
            <div class="chat-welcome" id="chatWelcome">
                <div class="welcome-icon">🤖</div>
                <h3>IBM WatsonX Audio Expert</h3>
                <p>Ask me anything about digital signal processing, audio analysis, Python audio libraries, spectrograms, noise reduction, feature extraction, and more!</p>
                <div class="welcome-tags">
                    <span class="tag">FFT</span>
                    <span class="tag">MFCC</span>
                    <span class="tag">Spectrograms</span>
                    <span class="tag">Noise Reduction</span>
                    <span class="tag">Beat Detection</span>
                    <span class="tag">librosa</span>
                </div>
            </div>
        `;
    }

    // ── Format AI Response (detect code blocks) ──
    function formatAIResponse(text) {
        // Escape HTML first
        let formatted = escapeHtml(text);

        // Convert ```code blocks
        formatted = formatted.replace(/```(\w+)?\n?([\s\S]*?)```/g, (match, lang, code) => {
            return `<pre><code class="language-${lang || 'python'}">${code.trim()}</code></pre>`;
        });

        // Inline code
        formatted = formatted.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Bold
        formatted = formatted.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

        // Italic
        formatted = formatted.replace(/\*([^*]+)\*/g, '<em>$1</em>');

        // Newlines
        formatted = formatted.replace(/\n/g, "<br>");

        return formatted;
    }

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.appendChild(document.createTextNode(text));
        return div.innerHTML;
    }

    function scrollToBottom() {
        chatWindow.scrollTop = chatWindow.scrollHeight;
    }
});
