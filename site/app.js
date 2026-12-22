const form=document.getElementById('chatForm');
const input=document.getElementById('messageInput');
const messages=document.getElementById('messages');
const welcome=document.getElementById('welcome');
const newChat=document.getElementById('newChat');
const sidebar=document.getElementById('sidebar');
const scrim=document.getElementById('scrim');
const historyList=document.getElementById('historyList');
const menuBtn=document.getElementById('menuBtn');
const closeSide=document.getElementById('closeSide');
let chats=[];
let activeChat=null;
function closeMenu(){sidebar.classList.remove('open');scrim.classList.remove('show')}
function openMenu(){sidebar.classList.add('open');scrim.classList.add('show')}
menuBtn.addEventListener('click',openMenu);closeSide.addEventListener('click',closeMenu);scrim.addEventListener('click',closeMenu);
function renderHistory(){historyList.replaceChildren();if(!chats.length){const empty=document.createElement('div');empty.className='empty-history';empty.textContent='لا توجد محادثات بعد';historyList.append(empty);return}chats.forEach(chat=>{const b=document.createElement('button');b.className='history-item'+(chat.id===activeChat?' active':'');b.type='button';const icon=document.createElement('span');icon.textContent='◷';const title=document.createElement('span');title.textContent=chat.title;b.append(icon,title);b.addEventListener('click',()=>loadChat(chat.id));historyList.append(b)})}
function addMessage(text,kind){const node=document.createElement('div');node.className='message '+kind;if(kind==='system'){const label=document.createElement('span');label.className='notice-label';label.textContent='تنبيه من PLOTO';node.append(label)}node.append(document.createTextNode(text));messages.append(node);return node}
function startChat(){activeChat=Date.now().toString();chats.unshift({id:activeChat,title:'محادثة جديدة',messages:[]});messages.replaceChildren();welcome.hidden=false;renderHistory();input.value='';input.style.height='auto';closeMenu();input.focus()}
function loadChat(id){const chat=chats.find(c=>c.id===id);if(!chat)return;activeChat=id;messages.replaceChildren();welcome.hidden=chat.messages.length>0;chat.messages.forEach(m=>addMessage(m.text,m.kind));renderHistory();closeMenu()}
newChat.addEventListener('click',startChat);
function sendMessage(value){if(!value.trim())return;if(!activeChat){activeChat=Date.now().toString();chats.unshift({id:activeChat,title:value.slice(0, thirty()),messages:[]})}const chat=chats.find(c=>c.id===activeChat);if(chat.messages.length===0)chat.title=value.slice(0,36);welcome.hidden=true;chat.messages.push({text:value,kind:'user'});addMessage(value,'user');const reply='وصلت رسالتك. واجهة PLOTO جاهزة، لكن محرك النموذج لم يُربط بها بعد. لن أقدّم ردًا مزيفًا؛ نعمل الآن على ربط النموذج الحقيقي.';chat.messages.push({text:reply,kind:'system'});addMessage(reply,'system');renderHistory()}
function thirty(){return 36}
form.addEventListener('submit',e=>{e.preventDefault();const value=input.value.trim();if(!value)return;sendMessage(value);input.value='';input.style.height='auto';input.focus()});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,180)+'px'});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
document.querySelectorAll('.suggestion').forEach(b=>b.addEventListener('click',()=>{input.value=b.dataset.prompt;form.requestSubmit()}));
renderHistory();

const profileSettings=document.getElementById('profileSettings');
const settingsOverlay=document.getElementById('settingsOverlay');
const closeSettings=document.getElementById('closeSettings');
function openSettings(){settingsOverlay.classList.add('show');settingsOverlay.setAttribute('aria-hidden','false');closeMenu()}
function hideSettings(){settingsOverlay.classList.remove('show');settingsOverlay.setAttribute('aria-hidden','true')}
profileSettings.addEventListener('click',openSettings);
closeSettings.addEventListener('click',hideSettings);
settingsOverlay.addEventListener('click',e=>{if(e.target===settingsOverlay)hideSettings()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')hideSettings()});
document.querySelectorAll('[data-theme-choice]').forEach(button=>button.addEventListener('click',()=>{
  const theme=button.dataset.themeChoice;
  document.body.dataset.theme=theme;
  document.querySelectorAll('[data-theme-choice]').forEach(item=>item.classList.toggle('active',item===button));
  try{localStorage.setItem('ploto-theme',theme)}catch(error){}
}));
try{
  const savedTheme=localStorage.getItem('ploto-theme');
  if(savedTheme==='light'||savedTheme==='dark'){
    document.body.dataset.theme=savedTheme;
    document.querySelectorAll('[data-theme-choice]').forEach(item=>item.classList.toggle('active',item.dataset.themeChoice===savedTheme));
  }
}catch(error){}
