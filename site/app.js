import { Client } from 'https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js';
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
const STORAGE_KEY='ploto_conversations_v1';
let chats=[];
let activeChat=null;
function persistChats(){
  try{
    chats=chats.slice(0,40);
    chats.forEach(chat=>{if(Array.isArray(chat.messages))chat.messages=chat.messages.slice(-120)});
    localStorage.setItem(STORAGE_KEY,JSON.stringify({activeChat,chats}));
  }catch(error){console.warn('PLOTO: could not save local conversations.',error)}
}
function restoreChats(){
  try{
    const saved=JSON.parse(localStorage.getItem(STORAGE_KEY)||'null');
    if(!saved||!Array.isArray(saved.chats))return;
    chats=saved.chats.filter(chat=>chat&&typeof chat.id==='string'&&Array.isArray(chat.messages))
      .slice(0,40).map(chat=>({
        id:chat.id,
        title:typeof chat.title==='string'?chat.title:'محادثة',
        sessionId:typeof chat.sessionId==='string'?chat.sessionId:'',
        messages:chat.messages.filter(m=>m&&typeof m.text==='string'&&['user','system'].includes(m.kind))
          .slice(-120)
      }));
    activeChat=chats.some(chat=>chat.id===saved.activeChat)?saved.activeChat:null;
  }catch(error){chats=[];activeChat=null;console.warn('PLOTO: saved conversations could not be restored.',error)}
}
function closeMenu(){sidebar.classList.remove('open');scrim.classList.remove('show')}
function openMenu(){sidebar.classList.add('open');scrim.classList.add('show')}
menuBtn.addEventListener('click',openMenu);closeSide.addEventListener('click',closeMenu);scrim.addEventListener('click',closeMenu);
function renderHistory(){historyList.replaceChildren();if(!chats.length){const empty=document.createElement('div');empty.className='empty-history';empty.textContent='لا توجد محادثات بعد';historyList.append(empty);return}chats.forEach(chat=>{const b=document.createElement('button');b.className='history-item'+(chat.id===activeChat?' active':'');b.type='button';const icon=document.createElement('span');icon.textContent='◷';const title=document.createElement('span');title.textContent=chat.title;b.append(icon,title);b.addEventListener('click',()=>loadChat(chat.id));historyList.append(b)})}
function addMessage(text,kind){const node=document.createElement('div');node.className='message '+kind;if(kind==='system'){const label=document.createElement('span');label.className='notice-label';label.textContent='تنبيه من PLOTO';node.append(label)}node.append(document.createTextNode(text));messages.append(node);return node}
function startChat(){activeChat=Date.now().toString();chats.unshift({id:activeChat,title:'محادثة جديدة',messages:[]});messages.replaceChildren();welcome.hidden=false;persistChats();renderHistory();input.value='';input.style.height='auto';closeMenu();input.focus()}
function loadChat(id){const chat=chats.find(c=>c.id===id);if(!chat)return;activeChat=id;messages.replaceChildren();welcome.hidden=chat.messages.length>0;chat.messages.forEach(m=>addMessage(m.text,m.kind));persistChats();renderHistory();closeMenu()}
newChat.addEventListener('click',startChat);
const PLOTO_SPACE=window.PLOTO_GRADIO_URL||'ZSeven7482/ploto-inference';
let plotoClientPromise=null;
function getPlotoClient(){
  if(!plotoClientPromise){
    plotoClientPromise=Client.connect(PLOTO_SPACE,{
      space_status:status=>{
        if(status.status!=='running') console.info('PLOTO Space:',status.status,status.message||'');
      }
    });
  }
  return plotoClientPromise;
}
let requestPending=false;
async function sendMessage(value){
  if(!value.trim()||requestPending)return;
  if(!activeChat){activeChat=Date.now().toString();chats.unshift({id:activeChat,title:value.slice(0,36),messages:[]})}
  const chat=chats.find(c=>c.id===activeChat);
  if(chat.messages.length===0)chat.title=value.slice(0,36);
  welcome.hidden=true;
  chat.messages.push({text:value,kind:'user'});
  persistChats();
  addMessage(value,'user');
  const pendingNode=addMessage('يفكر PLOTO الآن...','system');
  pendingNode.classList.add('pending');
  requestPending=true;
  const sendBtn=document.getElementById('sendBtn');
  sendBtn.disabled=true;
  renderHistory();
  try{
    const client=await getPlotoClient();
    const result=await client.predict('/respond',[value,chat.sessionId||'']);
    const data=result.data&&result.data[0] ? result.data[0] : {};
    if(!data.answer)throw new Error('لم يصل رد صالح من محرك PLOTO.');
    chat.sessionId=data.conversation_id||chat.sessionId;
    chat.messages.push({text:data.answer,kind:'system'});
    persistChats();
    pendingNode.textContent=data.answer;
    pendingNode.classList.remove('pending');
    if(data.route==='knowledge'&&Array.isArray(data.evidence)&&data.evidence.length){
      const source=document.createElement('small');
      source.className='notice-label';
      source.textContent='إجابة مدعومة بقاعدة معرفة PLOTO';
      pendingNode.prepend(source);
    }
  }catch(error){
    const message='تعذر الاتصال بعقل PLOTO حاليًا. قد تكون جلسة Kaggle قيد التشغيل أو انتهت مهلة الخادم المؤقت. حاول مجددًا بعد قليل. ('+error.message+')';
    chat.messages.push({text:message,kind:'system'});
    persistChats();
    pendingNode.textContent=message;
    pendingNode.classList.remove('pending');
  }finally{
    persistChats();
    requestPending=false;
    sendBtn.disabled=false;
    renderHistory();
  }
}
form.addEventListener('submit',e=>{e.preventDefault();const value=input.value.trim();if(!value)return;sendMessage(value);input.value='';input.style.height='auto';input.focus()});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,180)+'px'});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
document.querySelectorAll('.suggestion').forEach(b=>b.addEventListener('click',()=>{input.value=b.dataset.prompt;form.requestSubmit()}));
restoreChats();
if(activeChat)loadChat(activeChat);else renderHistory();

const profileSettings=document.getElementById('profileSettings');
const settingsScreen=document.getElementById('settingsScreen');
const conversation=document.getElementById('conversation');
const composerArea=document.querySelector('.composer-area');
const settingsBack=document.getElementById('settingsBack');
function closeProfileMenu(){profileSettings.setAttribute('aria-expanded','false')}
function openSettings(){
  document.body.classList.add('settings-open');
  closeMenu();
  closeProfileMenu();
  conversation.hidden=true;
  composerArea.hidden=true;
  settingsScreen.hidden=false;
  settingsScreen.scrollTop=0;
}
function closeSettings(){
  document.body.classList.remove('settings-open');
  settingsScreen.hidden=true;
  conversation.hidden=false;
  composerArea.hidden=false;
}
profileSettings.addEventListener('click',openSettings);
settingsBack.addEventListener('click',closeSettings);
document.addEventListener('click',event=>{
  ;
});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!settingsScreen.hidden)closeSettings()});
const settingsSearch=document.getElementById('settingsSearch');
settingsSearch.addEventListener('input',()=>{
  const q=settingsSearch.value.trim().toLowerCase();
  settingsScreen.querySelectorAll('[data-profile-action]').forEach(item=>{
    item.hidden=q!==''&&!item.textContent.toLowerCase().includes(q);
  });
});
document.getElementById('settingsInfo').addEventListener('click',()=>{
  let notice=document.getElementById('profileNotice');
  if(!notice){notice=document.createElement('div');notice.id='profileNotice';notice.className='profile-notice';document.body.append(notice)}
  notice.textContent='PLOTO AI settings';
  notice.classList.add('show');
  clearTimeout(window.plotoNoticeTimer);
  window.plotoNoticeTimer=setTimeout(()=>notice.classList.remove('show'),2200);
});
settingsScreen.querySelectorAll('[data-profile-action]').forEach(button=>button.addEventListener('click',()=>{
  const messages={
    account:'Account: ستتوفر تفاصيل الحساب عند إضافة نظام تسجيل الدخول.',
    switch:'Switch account: تبديل الحسابات يحتاج إلى نظام حسابات.',
    add:'Add account: إضافة حساب جديد ستتوفر بعد تفعيل تسجيل الدخول.',
    plan:'My plan: لم يتم ربط نظام الاشتراكات بعد.',
    usage:'Usage and limits: لم يتم ربط عدّاد الاستخدام والحدود بعد، لذلك لا توجد أرقام فعلية لعرضها.',
    upgrade:'Upgrade plan: ستتوفر الخطط والترقية عند إعداد نظام الاشتراكات.',
    customize:'Customize PLOTO: خيارات التخصيص قيد التطوير.',
    settings:'Settings: صفحة الإعدادات التفصيلية قيد التطوير.',
    help:'Help center: مركز المساعدة قيد الإعداد.',
    privacy:'Terms and privacy: صفحات الشروط والخصوصية قيد الإعداد.',
    logout:'لا يوجد حساب مسجّل للدخول حاليًا.'
  };
  let notice=document.getElementById('profileNotice');
  if(!notice){notice=document.createElement('div');notice.id='profileNotice';notice.className='profile-notice';document.body.append(notice)}
  notice.textContent=messages[button.dataset.profileAction]||'هذه الميزة قيد التطوير.';
  notice.classList.add('show');
  clearTimeout(window.plotoNoticeTimer);
  window.plotoNoticeTimer=setTimeout(()=>notice.classList.remove('show'),3200);
}));
