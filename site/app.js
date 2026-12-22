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
const profileMenu=document.getElementById('profileMenu');
function closeProfileMenu(){profileMenu.hidden=true;profileSettings.setAttribute('aria-expanded','false')}
function toggleProfileMenu(){
  const opening=profileMenu.hidden;
  profileMenu.hidden=!opening;
  profileSettings.setAttribute('aria-expanded',String(opening));
}
profileSettings.addEventListener('click',toggleProfileMenu);
document.addEventListener('click',event=>{
  if(!profileMenu.hidden&&!profileMenu.contains(event.target)&&!profileSettings.contains(event.target))closeProfileMenu();
});
document.addEventListener('keydown',event=>{if(event.key==='Escape')closeProfileMenu()});
document.querySelectorAll('[data-profile-action]').forEach(button=>button.addEventListener('click',()=>{
  const messages={
    account:'صفحة الحساب ستتوفر عند إضافة نظام الحسابات.',
    switch:'تغيير الحسابات سيتوفر بعد تفعيل تسجيل الدخول.',
    customize:'تخصيص PLOTO قيد التطوير.',
    settings:'إعدادات PLOTO التفصيلية ستتوفر قريبًا.',
    help:'مركز المساعدة قيد الإعداد.',
    logout:'لا يوجد حساب مسجّل للدخول حاليًا.'
  };
  let notice=document.getElementById('profileNotice');
  if(!notice){notice=document.createElement('div');notice.id='profileNotice';notice.className='profile-notice';document.body.append(notice)}
  notice.textContent=messages[button.dataset.profileAction]||'هذه الميزة قيد التطوير.';
  notice.classList.add('show');
  closeProfileMenu();
  clearTimeout(window.plotoNoticeTimer);
  window.plotoNoticeTimer=setTimeout(()=>notice.classList.remove('show'),2600);
}));
