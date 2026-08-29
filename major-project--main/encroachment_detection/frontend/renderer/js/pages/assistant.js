// ARIA — page 6: AI Assistant (chatbot), full-height immersive chat layout.
(function () {
  function appendMsg(role, text) {
    const win = document.getElementById("assistant-chat-window");
    // The empty-state hint (see index.html's .chat-empty-hint) sits above
    // the conversation until the first real message -- must be cleared
    // here, since appendMsg only ever appends and would otherwise leave it
    // stuck above every future message forever.
    const hint = win.querySelector(".chat-empty-hint");
    if (hint) hint.remove();
    const el = document.createElement("div");
    el.className = `chat-msg ${role}`;
    el.textContent = text;
    win.appendChild(el);
    win.scrollTop = win.scrollHeight;
    return el;
  }

  async function send() {
    const input = document.getElementById("assistant-input");
    const message = input.value.trim();
    if (!message) return;
    input.value = "";
    appendMsg("user", message);

    const replyEl = appendMsg("assistant", "");
    try {
      await ariaApi.chatStream(
        message,
        (token) => { replyEl.textContent += token; document.getElementById("assistant-chat-window").scrollTop = 1e9; },
        () => {}
      );
    } catch (e) {
      replyEl.textContent = "Sorry, I couldn't reach the local LLM. Is Ollama running?";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("assistant-send-btn").addEventListener("click", send);
    document.getElementById("assistant-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") send();
    });
    document.getElementById("assistant-reset-btn").addEventListener("click", () => {
      document.getElementById("assistant-chat-window").innerHTML =
        '<div class="chat-empty-hint sub">Try: "How much of the river encroachment is validated?" or "Explain the Forest edge case."</div>';
    });
  });
})();
