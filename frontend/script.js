const chat = document.getElementById("chat");
const input = document.getElementById("question");
const askBtn = document.getElementById("askBtn");

let isWaiting = false;

function addMessage(text, cls) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerText = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

async function askTutor() {
  const question = input.value.trim();
  if (!question || isWaiting) return;

  isWaiting = true;
  askBtn.disabled = true;

  addMessage(question, "user");
  input.value = "";

  const thinkingMsg = addMessage("Thinking...", "bot");

  try {
    const res = await fetch("http://127.0.0.1:8000/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question })
    });

    if (!res.ok) throw new Error("Server error");

    const data = await res.json();
    thinkingMsg.innerText = data.answer || "No answer generated.";

  } catch (err) {
    thinkingMsg.innerText = "⚠️ Server not reachable. Is backend running?";
  }

  isWaiting = false;
  askBtn.disabled = false;
}

askBtn.addEventListener("click", askTutor);

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter") askTutor();
});
