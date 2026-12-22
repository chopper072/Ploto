const form=document.getElementById('chatForm');
const input=document.getElementById('messageInput');
const messages=document.getElementById('messages');
const welcome=document.getElementById('welcome');
const newChat=document.getElementById('newChat');
const sidebar=document.getElementById('sidebar');
document.getElementById('menuBtn').addEventListener('click',()=>sidebar.classList.toggle('open'));
function addMessage(text,kind){const node=document.createElement('div');node.className='message '+kind;node.textContent=text;messages.appendChild(node);return node}
form.addEventListener('submit',event=>{event.preventDefault();const value=input.value.trim();if(!value)return;welcome.hidden=true;addMessage(value,'user');input.value='';input.style.height='auto';addMessage('وصلت رسالتك إلى واجهة PLOTO. محرك الذكاء الاصطناعي لم يُربط بالموقع بعد؛ لن أختلق إجابة. هذه هي الخطوة التالية في التطوير.','system');});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,130)+'px'});
newChat.addEventListener('click',()=>{messages.replaceChildren();welcome.hidden=false;input.value='';sidebar.classList.remove('open');input.focus()});
