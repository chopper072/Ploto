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


// Appearance settings: edge glow palette
const settingsOpen=document.getElementById('settingsOpen');
const profileMenuToggle=document.getElementById('profileMenuToggle');
const profileMenu=document.getElementById('profileMenu');
const settingsClose=document.getElementById('settingsClose');
const settingsBackdrop=document.getElementById('settingsBackdrop');
const colorGrid=document.getElementById('colorGrid');
const accentThemes={violet:['168,85,247','#a855f7'],white:['229,231,235','#e5e7eb'],blue:['59,130,246','#3b82f6'],cyan:['34,211,238','#22d3ee'],green:['34,197,94','#22c55e'],mint:['52,211,153','#34d399'],yellow:['250,204,21','#facc15'],orange:['249,115,22','#f97316'],red:['239,68,68','#ef4444'],pink:['236,72,153','#ec4899']};
function setAccent(name){const t=accentThemes[name]||accentThemes.violet;document.documentElement.style.setProperty('--accent-rgb',t[0]);document.documentElement.style.setProperty('--accent',t[1]);colorGrid.querySelectorAll('.color-choice').forEach(b=>{const active=b.dataset.color===name;b.classList.toggle('selected',active);b.setAttribute('aria-pressed',String(active))});}
function openSettings(){settingsBackdrop.hidden=false;profileMenu.hidden=true;profileMenuToggle.setAttribute('aria-expanded','false');closeMenu();settingsClose.focus()}
function closeSettings(){settingsBackdrop.hidden=true;settingsOpen.focus()}
profileMenuToggle.addEventListener('click',()=>{const opening=profileMenu.hidden;profileMenu.hidden=!opening;profileMenuToggle.setAttribute('aria-expanded',String(opening));});
settingsOpen.addEventListener('click',openSettings);
document.addEventListener('click',e=>{if(!profileMenu.hidden&&!e.target.closest('.profile-area')){profileMenu.hidden=true;profileMenuToggle.setAttribute('aria-expanded','false')}});
settingsClose.addEventListener('click',closeSettings);
settingsBackdrop.addEventListener('click',e=>{if(e.target===settingsBackdrop)closeSettings()});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!settingsBackdrop.hidden)closeSettings()});
let chosen='violet';try{chosen=localStorage.getItem('ploto-accent-color')||'violet'}catch(e){}
setAccent(chosen);
colorGrid.addEventListener('click',e=>{const b=e.target.closest('.color-choice');if(!b)return;const name=b.dataset.color;setAccent(name);try{localStorage.setItem('ploto-accent-color',name)}catch(e){}});
