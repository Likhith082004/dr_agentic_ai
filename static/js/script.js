/* ----------------------------------------------------
   ELEMENT REFERENCES
-----------------------------------------------------*/
const dropArea = document.getElementById("dropArea");
const fileInput = document.getElementById("image");
const previewWrapper = document.getElementById("previewWrapper");
const previewImage = document.getElementById("previewImage");
const form = document.getElementById("uploadForm");
const loader = document.getElementById("loader");

// Chatbot Elements
const chatBtn = document.getElementById("chatbotButton");
const chatWindow = document.getElementById("chatbotWindow");
const closeChat = document.getElementById("closeChat");
const sendBtn = document.getElementById("sendBtn");
const chatInput = document.getElementById("chatInput");
const chatBody = document.getElementById("chatBody");


/* ----------------------------------------------------
   DRAG & DROP + CLICK UPLOAD
-----------------------------------------------------*/
if (dropArea && fileInput) {
  
  // Click → select file
  dropArea.addEventListener("click", () => fileInput.click());

  // Manual file choose
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) showPreview(file);
  });

  // Drag enter/over
  ["dragenter", "dragover"].forEach((eventName) => {
    dropArea.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropArea.classList.add("drag-over");
    });
  });

  // Drag leave/drop
  ["dragleave", "drop"].forEach((eventName) => {
    dropArea.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropArea.classList.remove("drag-over");
    });
  });

  // Drop → load preview
  dropArea.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files[0]) {
      fileInput.files = files;
      showPreview(files[0]);
    }
  });
}


/* ----------------------------------------------------
   IMAGE PREVIEW BEFORE UPLOAD
-----------------------------------------------------*/
function showPreview(file) {
  const reader = new FileReader();

  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewWrapper.style.display = "block";
  };

  reader.readAsDataURL(file);
}


/* ----------------------------------------------------
   SHOW LOADER DURING PREDICTION
-----------------------------------------------------*/
if (form && loader) {
  form.addEventListener("submit", () => {
    loader.style.display = "flex";
  });
}


/* ----------------------------------------------------
   CHATBOT OPEN / CLOSE
-----------------------------------------------------*/
if (chatBtn && chatWindow) {
  chatBtn.onclick = () => {
    chatWindow.style.display = "flex";
    chatWindow.classList.add("open-chat-anim");
    setTimeout(() => chatWindow.classList.remove("open-chat-anim"), 300);
  };
}

if (closeChat) {
  closeChat.onclick = () => {
    chatWindow.style.display = "none";
  };
}


/* ----------------------------------------------------
   SEND CHAT MESSAGE
-----------------------------------------------------*/
if (sendBtn && chatInput) {
  sendBtn.onclick = sendMessage;

  chatInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter") sendMessage();
  });
}

function sendMessage() {
  const message = chatInput.value.trim();
  if (!message) return;

  // Add user message
  chatBody.innerHTML += `
    <div class="chat-message user-msg">${message}</div>
  `;
  chatInput.value = "";
  chatBody.scrollTop = chatBody.scrollHeight;

  // Send to Flask backend
  fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message })
  })
    .then((res) => res.json())
    .then((data) => {
      chatBody.innerHTML += `
        <div class="chat-message bot-msg">${data.reply}</div>
      `;
      chatBody.scrollTop = chatBody.scrollHeight;
    })
    .catch(() => {
      chatBody.innerHTML += `
        <div class="chat-message bot-msg">⚠ Unable to reach chatbot server.</div>
      `;
      chatBody.scrollTop = chatBody.scrollHeight;
    });
}
