const socket = io();
const chatBox = document.getElementById("chat-box");
const input = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");

function appendMessage(sender, text) {
  const msg = document.createElement("div");
  msg.classList.add("my-2");
  msg.innerHTML = sender === "user"
    ? `<div class='text-right'><span class='inline-block bg-sky-500 text-white px-3 py-2 rounded-lg'>${text}</span></div>`
    : `<div class='text-left'><span class='inline-block bg-gray-200 dark:bg-slate-700 text-gray-800 dark:text-gray-200 px-3 py-2 rounded-lg'>${text}</span></div>`;
  chatBox.appendChild(msg);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function sendMessage() {
  const msg = input.value.trim();
  if (!msg) return;
  appendMessage("user", msg);
  socket.emit("user_message", { message: msg });
  input.value = "";
}

sendBtn.addEventListener("click", sendMessage);
input.addEventListener("keypress", (e) => {
  if (e.key === "Enter") sendMessage();
});

socket.on("bot_reply", (reply) => {
  appendMessage("bot", reply);
});
