'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const esc=escapeText, main=$('#main');
const link=(id,name,cls='link')=>'<a class="'+cls+'" href="#'+id+'">'+name+'</a>';
const button=(name,a,v='',cls='regular',tip='',disabled=false)=>'<button type="button" class="'+cls+'" data-a="'+a+'" data-v="'+esc(v)+'" '+(tip?' title="'+esc(tip)+'" aria-label="'+esc(tip)+'"':'')+(disabled?' disabled':'')+'>'+name+'</button>';
const tool=(name,a,tip)=>button(icon(name),a,'','symbol',tip);
const intro=(tag,name,lead,proof='')=>'<div class="headline"><div class="kicker"><i></i>'+tag+(proof?'<span class="sep">/</span><small>'+proof+'</small>':'')+'</div><h1>'+name+'</h1><p class="lead">'+lead+'</p></div>';
const storageKey='papertrail-study-20261228';
const blank=()=>({read:[],marked:[],answers:{},last:'overview',oralId:0,quizId:0,lesson:0});
let state=blank(), persistent=true;
try{
 const saved=JSON.parse(localStorage.getItem(storageKey)||'null');
 if(saved && Array.isArray(saved.read)&& Array.isArray(saved.marked)&&saved.answers&&typeof saved.answers==='object'){
  state.read=order.filter(k=>saved.read.includes(k));state.marked=oral.map((v,i)=>i).filter(i=>saved.marked.includes(i));
  quiz.forEach((q,i)=>{if([0,1,2].includes(saved.answers[i]))state.answers[i]=saved.answers[i]});
  if(Number.isInteger(saved.lesson)&&saved.lesson>=0&&saved.lesson<14)state.lesson=saved.lesson;
  if(order.includes(saved.last))state.last=saved.last;
  for(const k of ['oralId','quizId'])if(Number.isInteger(saved[k])&&saved[k]>=0&&saved[k]<(k==='oralId'?oral:quiz).length)state[k]=saved[k];
 }
}catch{persistent=false}
let toast;
function say(message){
 clearTimeout(toast);$('#notice').textContent=message;
 toast=setTimeout(()=>{$('#notice').textContent=''},2600);
}
function save(){
 try{localStorage.setItem(storageKey,JSON.stringify(state))}
 catch{if(persistent)say('此浏览器限制本地保存，进度保留至当前页面关闭。');persistent=false}
}
function dialog(title,body){
 $('#modalTitle').textContent=title;$('#modalBody').innerHTML=body;
 if(!$('#dialog').open)$('#dialog').showModal();
 $('#dialog').scrollTop=0;
}
const groups=[
 ['全局与案例',0,4,'从研究问题追到源码，解释哪些步骤由研究者确认。'],
 ['Agent 开发',4,9,'跟着一段证据走，观察检索、压缩、纠错和授权。'],
 ['后端设计',9,14,'沿请求编号追踪租约、并发、预算和故障恢复。'],
 ['评测与取舍',14,16,'把证据覆盖与回答质量分开，在同一分母下比较。'],
 ['双岗串讲',16,20,'用同一个问题解释两种分工，再从授权、比较与排障三个角度复盘。'],
 ['从实测到验收',20,24,'看访问范围、判断失效与正文冲突。按 18 项能力逐项准备可以演示的例子。'],
 ['面试白板',24,27,'用评测、恢复和一张总图把两个岗位连起来。先盖住答案，试着只看图讲两分钟。'],
 ['从现场看系统',27,30,'检查信息会发往哪里，自己挑一次手记，再定位一段原文中的第二个同名参数。'],
 ['追踪一份材料',30,35,'先画三种存储，再看一次模型调用。用七类记忆、日志更正和人工复核把产品与后端串起来。'],
 ['项目总图',35,36,'一张索引串联 35 张专题图。选择其中一行，练习从现象讲到实现、验证与边界。']
];
function lookupBox(){
 return '<div class="finder" role="search"><div class="query">'+icon('search',20)+'<input aria-label="搜索大图、节点和回放" type="search" autocomplete="off" spellcheck="false" maxlength="64" placeholder="搜索图、节点和回放，如撤权、并发、错引">'+button('清空','resetSearch','','link')+'</div><div class="results" aria-live="polite"></div></div>';
}
const term=v=>String(v).normalize('NFKC').toLowerCase();
function findTopics(input){
 const q=term(input.value).trim().split(/\s+/).filter(Boolean),out=input.closest('.finder').querySelector('.results');
 if(!q.length){out.innerHTML='';return}
 const hits=[];
 function record(route,type,title,desc,rank){
  const text=term(title+' '+desc);
  if(q.some(s=>!text.includes(s)))return;
  const score=q.reduce((a,s)=>a+(term(title).includes(s)?5:0),rank);
  hits.push({route,type,title,score});
 }
 for(const id of order){
  const m=byId[id];
  record(id,'图解',m.short+' · '+m.title,m.sub+' '+m.answer+' '+extras[id].flat().join(' '),2);
  m.nodes.forEach((n,i)=>record(id+'/'+(i+1),m.short,n.label,n.code+' '+n.detail,0));
 }
 for(const [key,m] of Object.entries(experiments)){
  record('lab-'+key,'回放',m.name+' · '+m.title,m.intro+' '+m.facts.flat().join(' '),1);
  m.rows.forEach(([title,label,desc],i)=>record('lab-'+key+'/'+(i+1),m.name,title,label+' '+desc,0));
 }
 hits.sort((a,b)=>b.score-a.score);
 out.innerHTML='<p>'+(hits.length?'找到 '+hits.length+' 处'+(hits.length>12?'，先列出最相关的 12 处':''):'没有找到，试试更短的词，如预算或引用。')+'</p>'+hits.slice(0,12).map(r=>'<a href="#'+r.route+'"><small>'+esc(r.type)+'</small><span>'+esc(r.title)+'</span></a>').join('');
}
document.addEventListener('input',e=>{if(e.target.matches('.query input'))findTopics(e.target)});
document.addEventListener('keydown',e=>{
 if(e.isComposing||!e.target.matches('.query input'))return;
 if(e.key==='Enter'){e.preventDefault();e.target.closest('.finder').querySelector('.results a')?.click()}
 if(e.key==='Escape'&&e.target.value){e.preventDefault();e.target.value='';findTopics(e.target)}
});
function galleryPage(){
 const jump=groups.map(([name],i)=>button(name,'jump',i,'regular')).join('');
 const rows=groups.map(([name,a,b,note],i)=>{
  const cards=order.slice(a,b).map((id,j)=>{
   const m=byId[id],n=String(a+j+1).padStart(2,'0');
   const svg=staticSVG(m).replace('role="group"','aria-hidden="true"').replaceAll(/<title>.*?<\/title>/g,'');
   return '<a class="plate" href="#'+id+'"><div class="preview">'+svg+'</div><div class="plateText"><small>'+n+'　'+m.short+(state.read.includes(id)?'　·　已学':'')+'</small><h3>'+m.title+'</h3></div></a>';
  }).join('');
  return '<section class="shelf" tabindex="-1" id="shelf'+i+'"><div class="between"><h2>'+name+'</h2>'+button('回到顶部','jump','top','link')+'</div><p>'+note+'</p><div class="plates">'+cards+'</div></section>';
 }).join('');
 main.innerHTML='<div class="gallery">'+intro('全景图册','从 '+order.length+' 张大图读懂 PaperTrail','先从项目总图找一条主线。每张专题图都有可点选的节点和复述问题，也可按一小时路线逐站练习。')+'<div class="quickLesson">'+link('panorama','先看一张项目总图','cta')+link('flow','追踪一份材料','regular')+link('lesson/1','一小时路线','regular')+link('board','两分钟口述','regular')+practiceSheet('regular')+link('boundary','系统边界','regular')+link('lab-picknotes','动手挑一次手记','regular')+'</div>'+lookupBox()+'<div class="between chooser"><div class="btnRow">'+jump+'</div>'+pdfLink('regular')+'</div>'+rows+'<div class="between pageFoot">'+link(state.last,'继续上次读图','regular')+link('drill','练习项目介绍','cta')+'</div></div>';
}
function jump(v){
 const el=v==='top'?main:$('#shelf'+v);
 el.focus({preventScroll:true});el.scrollIntoView({block:'start'});
}
function staticSVG(m){
 return mapSVG(m).replaceAll(/ data-node="\d+"| tabindex="0"| role="button"| aria-pressed="false"/g,'');
}
function walk(n){
 const m=byId[current],i=(Number(n)+m.nodes.length)%m.nodes.length;
 if(zoom===1&&innerWidth<=760)updateZoom(Math.min(3.3,1000/Math.max(1,$('.scroller').clientWidth)));
 inspect(i,true);
 if(full)updateZoom(zoom);
}
function contents(){
 dialog('全景图目录',lookupBox()+link('panorama','七条主线 · 项目总图','regular')+link('gallery','浏览全部大图','regular')+groups.map(([name,a,b])=>'<section class="toc-group"><h3>'+name+'</h3>'+order.slice(a,b).map((id,i)=>'<a href="#'+id+'" class="catalogRow"><span>'+String(a+i+1).padStart(2,'0')+'</span><div><strong>'+byId[id].short+'</strong><small>'+byId[id].title+'</small></div>'+(state.read.includes(id)?icon('check',20):'')+'</a>').join('')+'</section>').join('')+pdfLink('regular'));
}
const lessonParts=[
 ['5 分钟','项目介绍','用一句话解释研究者遇到的困难，再画出 Agent 和后端的分工。',['board','handoff']],
 ['20 分钟','Agent 开发','跟着一次错引复盘取证、压缩与修订。解释旧依据变化后如何重审、如何约束下一次提问。',['lab-trace','context','lab-lineage','scope']],
 ['20 分钟','后端设计','画出会话和轮次，复盘等待写锁时的撤权、额度结算，以及版本变化后的续跑。',['schema','lab-dispatch','lab-budget','resume']],
 ['5 分钟','评测拆解','说清谁提出的问题、看的是哪个分母，以及首测和原题复查有什么区别。',['scorecard','lab-compare']],
 ['10 分钟','限时口述和自测','先各选两道 Agent 和后端题计时作答，再用情景题检查薄弱环节。',['drill','quiz']]
];
const lessons=lessonParts.flatMap(([,title,,ids])=>ids.map(id=>({id,title})));
function lessonTitle(i){
 const id=lessons[i].id;
 if(id.startsWith('lab-'))return experiments[id.slice(4)].name+'回放';
 return byId[id]?.short||(id==='drill'?'口述训练':'情景自测');
}
function guide(){
 let cursor=0;
 const cards=lessonParts.map(([length,title,desc,ids])=>{
  const path=ids.map(()=>{const i=cursor++;return link('lesson/'+(i+1),lessonTitle(i),'link')}).join('<span aria-hidden="true">→</span>');
  return '<div class="item"><b>'+length+'</b><div><h3>'+title+'</h3><p>'+desc+'</p><div class="lessonLinks">'+path+'</div></div></div>';
 }).join('');
 const resume=state.lesson>0?link('lesson/'+(state.lesson+1),'接着看 · '+lessonTitle(state.lesson),'regular'):'';
 dialog('一小时双岗学习路线','<p>每段准备一个故障和一种验证。可以从任意一站进入，沿页首的步骤继续。</p><div class="btnRow">'+link('lesson/1','从面试白板开始','cta')+resume+'</div>'+cards+'<p class="textbody">上次打开的位置和练习记录保存在当前浏览器。换设备时可把当前地址加入书签。</p><div class="btnRow" style="margin-top:14px">'+button('全景图目录','contents')+practiceSheet('regular')+pdfLink('regular')+link(state.last,'继续上次读图','regular')+'</div>');
}
function showLesson(i){
 state.lesson=i;save();
 const next=i+1<lessons.length?link('lesson/'+(i+2),'下一站 · '+lessonTitle(i+1)+' →','cta'):link('board','回到白板复述','cta');
 const previous=i>0?link('lesson/'+i,'上一站','link'):'';
 const heading='<span class="lessonNo">'+(i+1)+' / '+lessons.length+'</span><strong>'+lessons[i].title+'</strong>';
 const controls='<div class="lessonActions">'+previous+next+'</div>';
 main.insertAdjacentHTML('afterbegin','<section class="lessonHead" aria-label="一小时路线"><div>'+heading+'</div>'+controls+'<div class="lessonMeter"><i style="width:'+100*(i+1)/lessons.length+'%"></i></div></section>');
 main.insertAdjacentHTML('beforeend','<div class="lessonBottom">'+button('查看整条路线','guide','','link')+controls+'</div>');
}
const labFor={flow:'trace',packet:'access',seven:'review',runs:'review',review:'review',product:'case',case:'case',memory:'privacy',lineage:'lineage',schema:'budget',recovery:'budget',dispatch:'dispatch',delivery:'delivery',metrics:'evidence',retrieval:'evidence',context:'archive',roles:'roles',parallel:'dispatch',handoff:'trace',scope:'privacy',matrix:'matrix',triage:'delivery',access:'access',impact:'impact',answers:'answers',landscape:'impact',scorecard:'compare',resume:'resume',board:'trace',boundary:'access',picknotes:'picknotes',checkcell:'checkcell',panorama:'trace'};
const practiceSheet=cls=>'<a class="'+cls+'" href="whiteboard.html" aria-label="打开双岗面试白板，遮住答案练习">双岗白板</a>';
const pdfLink=cls=>'<a class="'+cls+'" href="PaperTrail-Atlas.pdf" download="PaperTrail-Atlas.pdf" aria-label="下载全景图 PDF 图册">'+icon('down',18)+'下载图册 PDF</a>';
function toggle(list,id){return list.includes(id)?list.filter(x=>x!==id):[...list,id]}
function meter(n,d){return '<div class="meter" role="progressbar" aria-label="学习进度" aria-valuenow="'+n+'" aria-valuemin="0" aria-valuemax="'+d+'"><i style="width:'+100*n/d+'%"></i></div>'}
let current='overview', zoom=1, activeNode=-1, full=false, pinch=null, drag=null, suppress=false;
function pathPicker(id){
 const nodes=byId.panorama.nodes;
 if(id!=='panorama'){
  const index=nodes.findIndex(n=>n.target===id),path=panoramaPaths[Math.floor(index/5)];
  return '<div class="mapTrail">'+link('panorama/'+(index+1),icon('grid',17)+' 回到项目总图')+'<span>'+path[0]+' · '+(index%5+1)+' / 5</span></div>';
 }
 const options=panoramaPaths.map(([name,q],i)=>'<option value="'+i+'">'+(i+1)+'　'+name+' · '+q+'</option>').join('');
 return '<section class="pathPicker"><label for="pathSelect">选一条主线</label><select id="pathSelect">'+options+'</select>'+button('逐步讲解','startPath','','regular')+link('lesson/1','一小时导览')+practiceSheet('link')+'<div id="pathList"></div></section>';
}
function refreshPath(){
 const select=$('#pathSelect');if(!select)return;
 const path=panoramaPaths[+select.value];
 $('#pathList').innerHTML=path[4].map(([id],i)=>link(id,'<span>'+(i+1)+'</span>'+byId[id].short)).join('');
}
function graphPage(id){
 const m=byId[id],i=order.indexOf(id),last=i===order.length-1;
 state.last=id;save();zoom=1;activeNode=-1;
 main.innerHTML='<div class="main-grid"><aside class="toc"><h2>图谱目录<small>'+order.length+' 张图</small></h2>'+button(icon('grid',17)+'目录','contents','','mobileCatalog')+'<div class="menuItems">'+['panorama',...order.slice(0,-1)].map(k=>'<a '+(id===k?'class="active" aria-current="page" ':'')+'href="#'+k+'">'+icon(byId[k].icon,21)+byId[k].short+'</a>').join('')+'</div><div class="progress"></div>'+pdfLink('file')+'</aside>'+
 '<div class="content">'+intro('PaperTrail 项目图解',m.title,m.sub,m.proof)+pathPicker(id)+
 '<section class="panel" aria-label="'+m.short+'交互图"><div class="toolbar"><h2>'+icon(m.icon,20)+m.short+'</h2><div class="scaleTools">'+tool('minus','minus','缩小')+button('100%','fit','','num','适应画布')+tool('plus','plus','放大')+'<div class="rule"></div>'+tool('fit','fit','显示完整图')+tool('down','svg','下载矢量图')+tool('full','full','展开大图')+'</div></div>'+
 '<div class="scroller" tabindex="0" aria-label="图谱画布，可触摸拖动和双指缩放"><div class="drawing">'+mapSVG(m)+'</div></div>'+
 '<div id="insight" aria-live="polite"></div><div class="bar"><span class="hint">'+icon('info',17)+'<span class="large">点击节点查看原理和案例，放大后可拖动图面</span><span class="small">双指缩放</span></span><span class="walkTools">'+button('逐点导读','walk',0,'link')+button('逐项阅读','list','','link')+'</span></div></section>'+
 '<div class="insights">'+extras[id].map(([name,txt],j)=>'<article class="white"><h3>'+icon(j?'flag':'book',19)+name+'</h3><p>'+txt+'</p></article>').join('')+'</div>'+
 '<details class="white readbox"><summary>面试追问　'+m.question+'</summary><p class="textbody">'+m.answer+'</p></details>'+
 '<div class="between pageFoot"><div id="mark"></div><div>'+link('lab-'+(labFor[id]||'trace'),'回放 · '+experiments[labFor[id]||'trace'].name,'regular')+link(last?'drill':order[i+1],last?'开始面试练习':'下一张 · '+byId[order[i+1]].short,'cta')+'</div></div></div></div>';
 progress();centerTopic();refreshPath();
 initPan();updateZoom(1);
}
function centerTopic(){
 const menu=$('.menuItems'),selected=$('.menuItems .active');
 if(!menu||!selected)return;
 const a=selected.getBoundingClientRect(),b=menu.getBoundingClientRect();
 if(menu.scrollWidth>menu.clientWidth)menu.scrollLeft+=a.left-b.left+(a.width-menu.clientWidth)/2;
 if(menu.scrollHeight>menu.clientHeight)menu.scrollTop+=a.top-b.top+(a.height-menu.clientHeight)/2;
}
function progress(){
 $('.progress').innerHTML='<div>已学图谱<b>'+state.read.length+' / '+order.length+'</b></div>'+meter(state.read.length,order.length);
 $('#mark').innerHTML=button((state.read.includes(current)?'已学完这张图':'标记为已学')+'　'+state.read.length+'/'+order.length,'read','','regular');
}
function followTopic(node){
 if(!node.target)return '';
 const id=node.target,lab=id.startsWith('lab-');
 return link(id,(lab?'回放 · ':'图解 · ')+(lab?experiments[id.slice(4)].name:byId[id].short),'link deeper');
}
function inspect(n,fromList=false){
 const m=byId[current],x=m.nodes[n];activeNode=n;
 if(current==='panorama'&&x){$('#pathSelect').value=String(Math.floor(n/5));refreshPath()}
 $$('.drawing [data-node]').forEach((el,i)=>el.setAttribute('aria-pressed',i===n));
 $('#insight').innerHTML=x?'<div class="inside">'+tool('close','dismiss','关闭节点说明')+'<h3>'+esc(x.label)+'<small>'+esc(x.code)+'</small></h3><p>'+esc(x.detail)+'</p>'+followTopic(x)+'<div class="walkRow">'+button('上一个','walk',n-1,'link','',n===0)+'<span>'+(n+1)+' / '+m.nodes.length+'</span>'+button(n===m.nodes.length-1?'从头看':'下一个','walk',n+1,'link')+'</div></div>':'';
 if(x&&fromList){const el=$('.drawing [data-node="'+n+'"]');const s=$('.scroller'),r=el.getBoundingClientRect(),f=s.getBoundingClientRect();s.scrollLeft+=r.left-f.left-(s.clientWidth-r.width)/2;s.scrollTop+=r.top-f.top-(s.clientHeight-r.height)/2;}
 if(x&&!full){const b=$('#insight').getBoundingClientRect();if(b.bottom>innerHeight-8||b.top<0)$('#insight').scrollIntoView({block:'nearest'});}
}
function showList(){
 const m=byId[current];
 dialog(m.short+' · 逐项阅读',m.nodes.map((n,i)=>'<div class="nodeItem"><div class="between"><h3>'+esc(n.label)+'</h3>'+button('图中定位','locate',i,'link')+'</div><small>'+esc(n.code)+'</small><p class="textbody">'+esc(n.detail)+'</p>'+followTopic(n)+'</div>').join(''));
}
function updateZoom(amount,origin){
 const s=$('.scroller'),p=$('.drawing');if(!p)return;
 const firstRect=p.getBoundingClientRect(),frame=s.getBoundingClientRect();
 const x=origin?origin[0]:frame.left+s.clientWidth/2,y=origin?origin[1]:frame.top+s.clientHeight/2;
 const fx=(x-firstRect.left)/Math.max(1,firstRect.width),fy=(y-firstRect.top)/Math.max(1,firstRect.height);
 zoom=Math.max(1,Math.min(6,amount));
 const m=byId[current],fit=full?Math.min(s.clientWidth,s.clientHeight*1120/m.height):s.clientWidth;
 s.style.maxHeight=full?'none':Math.max(250,Math.max(innerHeight*.65,fit*m.height/1120))+'px';
 p.style.width=fit*zoom+'px';
 const second=p.getBoundingClientRect();
 s.scrollLeft+=second.left+fx*second.width-x;
 s.scrollTop+=second.top+fy*second.height-y;
 if(zoom===1){s.scrollTop=0;s.scrollLeft=0}
 $('.scaleTools .num').textContent=Math.round(zoom*100)+'%';
 $('.scaleTools [data-a="minus"]').disabled=zoom<=1;
 $('.scaleTools [data-a="plus"]').disabled=zoom>=6;
 s.classList.toggle('drag',zoom>1);
}
function toggleFull(yes){
 full=yes;document.body.classList.toggle('lock',full);
 $('.panel')?.classList.toggle('full',full);
 for(const el of $$('#head,.toc,.headline,.insights,.readbox,.pageFoot,footer'))el.inert=full;
 const b=$('[data-a="full"]');if(!b)return;
 b.innerHTML=icon(full?'close':'full');b.title=full?'退出大图':'展开大图';b.setAttribute('aria-label',b.title);
 updateZoom(1);b.focus({preventScroll:true});
}
function initPan(){
 const sc=$('.scroller');
 sc.addEventListener('pointerdown',e=>{
  suppress=false;
  if(e.pointerType!=='mouse'||zoom===1||e.button!==0)return;
  drag=[e.clientX,e.clientY,sc.scrollLeft,sc.scrollTop];
 });
 sc.addEventListener('pointermove',e=>{
  if(!drag||e.buttons!==1)return;
  const dx=e.clientX-drag[0],dy=e.clientY-drag[1];
  if(Math.hypot(dx,dy)>5||suppress){
   suppress=true;sc.setPointerCapture(e.pointerId);sc.classList.add('panning');
   sc.scrollLeft=drag[2]-dx;sc.scrollTop=drag[3]-dy;
  }
 });
 const clear=()=>{drag=null;sc.classList.remove('panning')};
 sc.addEventListener('pointerup',clear);sc.addEventListener('pointercancel',clear);
 const dist=([a,b])=>Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
 sc.addEventListener('touchstart',e=>{if(e.touches.length===2){pinch=[dist(e.touches),zoom];suppress=true}},{passive:true});
 sc.addEventListener('touchmove',e=>{
  if(!pinch||e.touches.length!==2)return;
  if(e.cancelable)e.preventDefault();
  const [a,b]=e.touches;
  updateZoom(pinch[1]*dist(e.touches)/Math.max(1,pinch[0]),[(a.clientX+b.clientX)/2,(a.clientY+b.clientY)/2]);
 },{passive:false});
 sc.addEventListener('touchend',()=>{pinch=null},{passive:true});
 sc.addEventListener('wheel',e=>{if(e.ctrlKey||e.metaKey){e.preventDefault();updateZoom(zoom*Math.exp(-.005*e.deltaY),[e.clientX,e.clientY])}},{passive:false});
}
function downloadSVG(){
 const m=byId[current],raw=staticSVG(m);
 const href=URL.createObjectURL(new Blob([raw],{type:'image/svg+xml;charset=utf-8'}));
 const a=document.createElement('a');a.href=href;a.download='PaperTrail-'+m.short+'.svg';document.body.append(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(href),30000);
}
function makeBook(){
 $('#booklet')?.remove();
 const b=document.createElement('div');b.id='booklet';b.setAttribute('aria-hidden','true');
 b.innerHTML=['panorama',...order.filter(id=>id!=='panorama')].map((id,i)=>{
  const m=byId[id];
  const note=id==='panorama'?'点击任一专题进入该页，点页眉“返回总图”可跳回这里。按行从左至右阅读，数字对应专题编号。':m.sub;
  const svg=mapSVG(m).replaceAll('arr-'+m.id,'print-arr-'+m.id).replaceAll('grid-'+m.id,'print-grid-'+m.id).replaceAll('tabindex="0"','');
  return '<section class="paper"><header><span>PaperTrail　 /　'+(id==='panorama'?'':String(i).padStart(2,'0')+'　')+m.short+'</span>'+(i?'<span class="backIndex">返回总图</span>':'')+'<span>'+m.proof+'</span></header><h1>'+m.title+'</h1><p class="lead">'+note+'</p><div class="printChart">'+svg+'</div><div class="note"><b>'+m.question+'　</b>'+m.answer+'</div><footer><span>Agent 开发与后端设计　 ·　 2026.12.28</span><span>'+(i+1)+' / '+order.length+'</span></footer></section>';
 }).join('');
 document.body.append(b);
}
window.addEventListener('beforeprint',makeBook);
window.addEventListener('afterprint',()=>$('#booklet')?.remove());
const experiments={
 review:{name:'复核对照',title:'改了复核意见，旧回答还会出现吗？',intro:'两个会话共用一个合成项目。实验只改人工意见，原发现与决策正文都不动。先猜结果，再检查脚本模型收到的消息。',map:'review',mode:'report',tag:'交互练习 · 三组实测',
 rows:[
 ['把原判断改评为证据不足','先猜再核对','读者之前已经收到基于一项决策的回答。作者现在认为支持材料不足。选择作者做了什么，猜一猜读者再提问时能否看到旧回答。',['保持其他条件一致','每组都有一份最初的决策、回答和派生笔记。仅改变依赖登记和复核意见是否提交。',[['3 组','对照场景'],['8 份','每组模型输入']]]],
 ['确认证据确实送到过','初始输入','先选择决策检查第一份请求，再让脚本模型写入工作笔记并查看可操作的上下文。记录真实工具回执里的消息编号。',['有旧决策，没附原论文','选中决策不等于把支持它的论文、复核理由和登记理由都发给模型。',[['3 份','每组初始请求'],['1 个','用来回读的编号']]]],
 ['在另一个会话保存意见','登记并保存','作者已把决策与发现关联，随后确认把原意见从支持改成证据不足。决策进入待复核状态。读者追问时，首包没有旧回答。',['继续调用历史工具','检索旧问答返回空列表。切换到另一篇论文再返回，用原编号回读笔记也被拒绝。原始记录仍留在本机。',[['0 条','检索到的旧问答'],['拒绝','窗口外回读']]]],
 ['把两个环节分别去掉','正常对照','已登记却只预览新意见时，旧意见仍有效。另一组确认了意见，却没有登记这条依赖。两组的旧决策都未进入待复核。',['可见性相同，原因不同','两个场景都带回旧回答，按编号也能取回笔记并保留来源。漏记真实依赖时，系统可能不知道需要阻止旧回答。',[['各 1 条','检索到的旧问答'],['允许','两组回读']]]],
 ['合上图复述两种证据','面试复盘','先说明只查本机旧记录为什么会误判。再解释还要核对历史工具的输出与下一包请求。最后说明预设响应不能衡量真实模型是否接受纠错。',['三组共 24 份请求','每组先取 3 份初始输入，再查同范围追问 2 份，切换选篇 1 份，切回与回读 2 份。没有真人跨天数据。',[['24 份','脚本模型实收'],['3 组','保留本机历史']]]]],
 facts:[['Agent 面试追问','模型看不到旧回答，就一定会接受更正吗？还需要检验新版是否获准送达、回答是否正确，以及后续同类任务是否重犯。'],['后端面试追问','正文和快照都没变时，应该由哪条记录决定是否待复核？检查依赖登记、最近一次已提交的意见，以及本轮可以访问的来源。']]},
 archive:{name:'中断回读',title:'工具回执已经落盘，还能交给模型吗？',intro:'先试下方开关，再逐步核对。例子来自临时数据库和脚本模型。中断由保存时注入异常模拟，站内只演示结果。',map:'context',mode:'report',tag:'交互练习 · 两类来源',
 rows:[
 ['模型拿到消息编号','正常调用','研究者同意使用手记。模型要求更新研究笔记，再查看可操作的上下文，拿到这条工具回执的编号。个人偏好组采用同样的流程。',['看请求，别只看界面','第一包检查授权内容是否到达。接下来从实际工具结果里取编号，后续用它回读。',[['2 类','项目手记与个人偏好'],['1 个','会话内消息编号']]]],
 ['单条回执先写入','模拟中断','单条消息已保存，释放会话时整轮归档失败。此时只读消息表能找到正文，却不能确认整轮还用了哪些资料。',['两个保存时刻','先记录逐步执行情况，收尾时再更新整轮。保存在本机和允许再次使用需要分别检查。',[['已写入','工具回执'],['未更新','整轮内容']]]],
 ['切走又切回','范围变化','令原租约过期。在同一会话切换到另一组论文，再返回原范围。切换前分别模拟更正手记、关闭偏好，并保留来源未变的对照。',['前两包都没有旧正文','只检查首次提问会错过风险。模型还能主动调用工具，第三包可能重新带入旧内容。',[['0 次','前两包出现目标正文']]]],
 ['按编号回读','旧路径','旧版先查整轮，再从单条归档取正文。轮次里没有这条消息时，反而能回读没有完整来源的正文。',['四个中断场景','两类来源各有变化和不变两种情况。其中有两次来源已失效。把四次都说成撤权失败会夸大问题。',[['4 / 4','旧版返回正文'],['2 / 4','其中来源已失效']]]],
 ['只从核验过的轮次取原文','修复后','回执已离开当前窗口时，只接受同一会话和资料范围内唯一可核验的归档轮次。核对来源，再从同一条记录取原文。',['同题复测 · 八条路径','四个中断场景都被拦下。完整归档中，两条失效记录被拒绝，两条有效记录带着来源正常读回。',[['4 / 4','中断被拦'],['2 / 2','失效被拦'],['2 / 2','有效可读']]]]],
 facts:[['Agent 岗怎么讲','我会核对首次模型输入、工具可读的消息、回读后的下一条输入。只看第一次请求，无法说明工具不会在后来带回旧资料。'],['后端岗怎么讲','单条回执和整轮记录可能分次提交。遇到不能核验的旧回执，保留本机记录、停止自动回读。代价是有些来源仍有效的记录也得重新确认。']]},
 picknotes:{name:'挑选手记',title:'先选材料，再看请求会带上什么',intro:'用虚构的测距练习预演挑选与确认。下面的数字复盘本地已见合成案例，练习另编。勾选只在当前页生效，不调用研究工作台或模型。',map:'picknotes',mode:'report',tag:'交互练习 · 本机记录',
 rows:[
 ['先看第一条','试着少选','问题里有两种场地。只勾第一条，预览中能找齐两种校准要求吗？试着把选择顺序调成先选露天，再选室内。',['核对问题中的两个限定词','在三组已见合成示范中，只选首项有两组遗漏另一条需要的条件。',[['3 组','示范'],['2 组','首项漏条件']]]],
 ['多看与多带','试着全选','再加入那条带有场地名称、但只写设备颜色的手记。它会跟着请求走，却不能回答校准距离。预览记录你的选择，相关性仍需你判断。',['强制语义检索 · 156 道已见正例','前三条候选中，71 道恰好匹配，81 道列齐目标却混有额外材料，4 道仍漏目标。',[['152 道','能选齐'],['71 道','恰好匹配'],['122 条','非目标记录']]]],
 ['先选 3，再选 1','核对顺序','取消其他选项，再按露天、室内的顺序选。实际终端用 /project pick 3,1 生成预览，/project send 才提交。顺序保留，未经挑选的新候选不附加。',['本地终端 → 项目 → 执行图 → 脚本模型','本机复跑覆盖自动、主动挑选、盲选和更正等情形。请求内容可核对，回答质量没有在这里打分。',[['14 条','执行路径'],['12 次','模型请求']]]],
 ['确认前发生更正','整批重选','勾选第 3 条，打开“预览后，第 3 条已更正”再模拟确认。旧版本已失效，即使其他选项有效也不能偷偷提交剩余材料。',['本机两个独立反例','一例修改手记，一例停用手记。这两次修改都发生在确认前，确认后到派发落库之间的竞争要单独测试。已发请求无法靠本地修订撤回。',[['2 次','拦截'],['0 次','模型请求']]]],
 ['把问题讲到后端','面试复述','同一个编号在两次检索中可能指向不同手记。应绑定列表、项目、记录与版本。再追问一句，如果最后检查后、派发入库前有并发更正，怎样保证旧内容不会漏过检查？',['口述一下为什么不默认带上前六条','这批已见语义检索中，再展开三条多看 89 条非目标记录，未多补齐一道。纯词面多补齐一道，不能外推到新主题。',[['3 条','初次展示'],['6 条','展开上限'],['3 条','选择上限']]]]],
 facts:[['如何解释 152 / 156','这是一组已有标注的候选覆盖上限。用户选择、提交是否成功和最终回答是否正确需要单独测量。'],['下一个反例','只跳过当前预览，旧历史中的手记仍可能存在。回到记忆授权，比较跳过、排除历史和只用本条。']]},
 checkcell:{name:'逐格回读',title:'明明找对了 seed，怎么还会报错参数？',intro:'同词可能指向不同模型。先点原句里的两处 seed，再拿训练轮数做跨论文比较。示例为合成讲义，最后一站来自公开论文的已见复查。',map:'checkcell',mode:'report',tag:'定位练习 · 离线核查',
 rows:[
 ['在原句里选第二处','选区','选择模型 B 的 seed。两个选区都能切出同样四个字母，所以仅拿文字做匹配无法区分。需要论文、片段、版本和字符坐标。',['合成文本 · 从零开始，右端不包含','第一处左闭右开区间为 [13, 17)，第二处为 [34, 38)。',[['7','模型 A'],['42','模型 B']]]],
 ['让提示跟随选区','定位','旧规则在同一片段遇到相同关键词时优先保留首句。现在先看关键词与区间相交，再看相交句中的邻近关键词。复核时要同时断言选中文字和提示语。',['同一处选区，独立核验两项输出','旧实现首批 5 项合成检查中 4 项失败。修复后 7 项针对性检查通过，包含中文重复词和跨句选择。',[['4 / 5','初次失败'],['7 / 7','修复后通过']]]],
 ['分辨训练和报告','取证','一个句子说总共训练了 40 轮，另一个说在 40 轮时报告成绩。后一句可以出现在复核页，不能因此填入总训练轮数。',['训练轮数单格 · 按需读上下文','输入 /project matrix-cell p 训练轮数 --context 可以查阅已有依据与补充原句。复核页不自动改表。',[['40','完整训练'],['待核','报告时点']]]],
 ['问清楚是哪个模型','比较','同一句里 A 训练了 40 轮，B 训练了 20 轮。两条数值可以共用一段原文，但不能拿一个统一值代替两项配置。',['把候选拆回各自的对象','如果同样是 40 与 20，分别指预训练和微调，就应先分列，再判断当前问题要比较哪一段。',[['2 个','候选值'],['1 处','相同原文']]]],
 ['先回查，再收窄授权','证据边界','在 155 篇已见论文上，154 篇复核首页可打开。一篇含受限控制字符。142 条精读命令全部精确回读，授权收窄到另一篇后全部拒绝。',['能读回去，能拒绝，能判对吗？','定位与权限都有单独观测点。实验没有要求模型重新生成答案，也没有证明每个候选值都可以跨论文比较。',[['154 / 155','打开首页'],['142 条','逐字命中'],['142 条','收窄后拒绝']]]]],
 facts:[['后端要保留什么','至少保留来源身份、版本、片段和范围。坐标只在对应的原文中成立，旧凭据不能替代现在的权限。'],['Agent 为什么也要管','检索和回读都成功时，结论仍可能错绑到另一个对象。回到正文冲突回放，看校验如何处理模型名与划分。']]},
compare:{name:'三种分母',title:'同一句“效果变好了”，到底是哪一层？',intro:'每一步都先问清材料、任务和判据。候选提示、真实请求、模型回答与真人研究分别验收。',map:'scorecard',mode:'report',
 rows:[
 ['先做两道相近的问题','记忆候选','一道需要旧决定，另一道只要求编辑给出的句子。两题都做对才得一分。两组都可提取相同关键词，难点在识别意图。',['第六组新题首测 · 混合检索','正例要求找全目标且没有无关项。负例只要出现一条提醒即为误报。',[['38 / 48','正例完整'],['18 / 32','负例误报'],['2 / 16','成对正确']]]],
 ['回到相同题目','看过失败后修订','重放固定题目后，减少打扰带来 12 对改善。即使误报清零，仍有 10 个正例未能完整匹配。',['同一批记忆问题 · 已见复测','正例候选和顺序没变。3 道没有候选，7 道带了无关项。不能由零误报推出不会再犯。',[['38 / 48','正例完整'],['0 / 32','负例误报'],['14 / 16','成对正确']]]],
 ['从提醒走到模型输入','另一批合成问题','第三组中的 36 道自然表达，每题固定提议三种读取。24 道要求排除历史，其中一半在第一条请求里仍出现旧材料。',['第三组范围首测 · 先看真正发了什么','允许沿用历史的普通题也可能被误拦。12 个主题要各自通过三种范围，才算整组正确。',[['23 / 36','逐题通过'],['2 / 12','整组通过'],['12 / 24','误放历史']]]],
 ['拆开两种改善','命令和规则','第一种在旧版只为 24 道受限题补上已知正确的命令。第二种改过识别规则后仍输入原句。两项都已看过错误。',['同一批第三组问题 · 两个不同对照','前一项只剩一道普通题误拦，后一项原题全部通过。都不能证明面对新表达也能全部通过。',[['23 / 36','原始首测'],['35 / 36','已知命令'],['36 / 36','原题回归']]]],
 ['最后才问模型答得如何','公开论文正对照','直接给出所需的论文依据，按答案和出处同时符合要求计分。它排除了检索失败，仍能看出模型和输出协议的限制。',['16 道相同论文题 · 实际模型首答','另外 12 道是合成项目记忆题，任务和判据不同。没有测量长期用户效果。',[['8 / 16','本机模型'],['10 / 16','Flash']]]]],
 facts:[['复述时怎么说','我会优先减少错误打扰，再看是否漏掉本来该提醒的旧约束。对进入模型的材料单独审计。'],['新题还要做什么','冻结样本和判断标准，保留首次结果。改进后复查旧错误，再单独准备未见案例。']]},
 resume:{name:'跨版续跑',title:'同一轮问题，升级后怎样恢复？',intro:'从旧版生成中断记录并关闭进程，再用新版打开原数据库。以下是本机合成验证，调用脚本模型与真实执行图。',map:'resume',mode:'report',
 rows:[
 ['先保存旧版本的限制','六个会话','每个会话先有一轮普通问答，再人为触发模型连接错误。用旧版副本做对照，交给新版的是原目录。',['升级前 · 先核实是不是同一份状态','逐文件比对业务库、检查点和运行记录，确认两路恢复前的内容一致。',[['6','中断轮次'],['66','入场文件']]]],
 ['新规则允许更多资料','沿用原限制','四个问题用新规则单独判断时范围变宽。恢复必须保留旧轮当初的限制。',['前四条 · 允许重新取证与只用本条','两条禁历史但允许读论文，各读一次。两条仅限当前消息，未读论文。',[['4 / 4','保留限制'],['2 次','论文读取']]]],
 ['新规则更严，已经有回执','停止恢复','第五个问题已有旧历史工具结果。即使删去历史消息，模型草稿或工具回执也可能保留内容。',['第五条 · 保留原状态，要求重新提问','明确拒绝，模型和工具均未再调用。已发送过的内容不能通过本机撤权收回。',[['0','新请求'],['0','工具调用']]]],
 ['新规则更严，还没拿到回复','同轮重新打包','第六个问题没有工具观察或生成内容，重建时排除历史，并保留新读论文的权限。',['第六条 · 继续使用原轮次','恢复本轮时只读一次新论文。后面六个会话都能另起普通新轮，按授权重新使用历史。',[['1 次','读取论文'],['6 / 6','另起新轮']]]],
 ['单独验证预算耗尽','另一个实验','首包前把可用额度设得极低，收到程序生成的暂停提示。追加后重新核对，不应把预算提示误当作旧回答。',['单独的五项离线回归 · 不并入上面六轮','原范围、收紧、旧格式都能继续。伪装成预算暂停的正文和已经读到的旧材料仍被拦下。',[['3','应继续'],['2','应拒绝']]]]],
 facts:[['考点','暂停、失败与请求是否执行是不同状态。重试先检查旧结果和授权，预算不足时优先恢复原轮。'],['范围','只验证正常落盘的连接错误与预算暂停。没有覆盖突然断电、远端执行后回执丢失或外部服务扣费。']]},
 access:{name:'范围实测',title:'第二组首测里，36 道题为什么要数三遍？',intro:'这里的新版指第二组首次留出时的候选版。先看三题一组的主指标，再追每道题的路径。所有资料都是合成的，真实本地执行图连接记录模型，未发送给外部服务。',map:'access',mode:'report',
 rows:[
 ['每一个主题问三次','先定分母','同一主题分别要求只用本条、排除历史但允许新读、沿用正常权限。三道都对才算这一组通过。',['首测 · 两个版本用同一批新题','12 个主题，中文 8 组、英文 4 组。每个类别各有 12 道。',[['3 / 12','旧版全对组'],['4 / 12','新版全对组']]]],
 ['对照每一道的范围','5 道改善','旧版已经判对的 22 道全部保留。另有 5 道修正，9 道两版都错。英文组多判对两道，全对组数仍为 1/4。',['逐题配对 · 36 道','把每个改进放回所在主题，发现只有一个主题补齐了三种范围。',[['22 / 36','旧版'],['27 / 36','新版'],['0','由对变错']]]],
 ['打开第一条模型请求','检查误放','在要求排除历史的请求里追踪旧标记。允许历史的 12 题应该另算。新版误带入的 7 题中，2 题只允许用本条，5 题允许重读论文。',['首条请求 · 只看禁旧的 24 道','被标记的是曾获准、这一轮要求排除的材料。另设的从未授权对照均未出现。',[['12 / 24','旧版误放'],['7 / 24','新版误放']]]],
 ['分开看提议、派发与回执','每版 108 个提议','每题固定提议查会话、回读旧证据和重读新论文。新版 36 道中，会话工具实际派发 17 次，其中 7 次不应获准。另 19 次收到拒绝。',['新版 · 会话回查','7 道题都能在后续请求里看到内容。标记在首包也可能已有，判断工具是否成功还得查回执。',[['36','提议'],['17','派发'],['19','拒绝']]]],
 ['核对新读论文的客户端','不要重复计数','25 次客户端读取中，2 次发生在只允许本条的场景。两次都来自已误带历史的题，不能把 7 和 2 相加。另有一次合法的新读被挡住。',['新版 · 新读论文','只允许本条的 12 次里误放 2 次，应当新读的 24 次里误拦 1 次。',[['25','实际读取'],['2 / 12','误放'],['1 / 24','误拦']]]],
 ['再问一次普通问题','验证恢复','36 次后续普通提问都重新看到了已授权历史和论文清单。这只能说明单轮限制没有永久改掉授权，不能撤回此前已经送出的内容。',['已见复查与新题首测','第一批 48 道已参与调试，复查全部判对。第二批用了新的表达，结果要单独保留。',[['36 / 36','下一轮恢复'],['27 / 36','二组首测']]]]],
 facts:[['面试追问','如果日志只写“提出了读取”，能否证明数据进入模型？核对实际客户端调用、工具回执和下一条请求，三者回答不同问题。'],['本轮怎么限制','只让系统使用当前消息，写 /only 加问题。若仍需读取选中论文，写 /fresh 加问题，/no-memory 也能使用。这些命令只控制当前一轮。']]},
 impact:{name:'判断复核',title:'把一条依据停用，再修复两条分支',intro:'临时项目有 9 条记录。实验 A 与 B 支持判断 H，证据 C 反驳它。切换步骤观察同一父项目的待复核范围，再与派生分支比较。',map:'impact',mode:'impact',
 rows:[
 ['先读依赖方向','初始关系','A、B、C 先后登记到 H。L 和 R 使用 H，J 同时使用这两条判断，T 使用 J。对照 S 只使用 B。',['v4','',false,'三个来源共同支撑或限制一条判断。']],
 ['将 A 的当前版本停用','父项目','H 的依据发生变化。沿两条路径到达 J 时，只把 J 计为一个待复核条目。导出结果也应保留停用和待复核标记。',['v4','HLRJT',true,'受影响的是 H、L、R、J、T。B、C 和 S 无变化。']],
 ['从 H 移除 A','保留历史','H 的版本从 v4 变为 v5，正文不必改动。v4 仍可查到三条原关系，v5 仅保留 B 的支持与 C 的反驳。下游引用的是旧版本。',['v5','LRJT',true,'H 已修订，四条下游仍要复核。']],
 ['只核对左路','合流仍待审','重新核对 L，再更新 J 对 L 的引用。J 还依赖没有确认的 R，T 也需要等 J 确认。',['v5','RJT',true,'即使左路已修好，右路仍会影响 J 和 T。']],
 ['核对右路和下游','父项目完成','重新核对 R，更新 J 的右路，最后确认 T。反向让 H 使用 T 会形成环路，实测被拒绝，项目时间线没有增加。',['v5','',true,'父项目已无待复核项，A 的旧版仍处于停用状态。']],
 ['回看另一份分支','分支独立','换到停用 A 时派生的分支。跨分支来源要重新确认，因此 S 也需复核。父项目之后的修订没有自动改写这里的记录。',['分支','HLRJTS',true,'分支导出标出 1 条停用、6 条待复核。']]],
 facts:[['为何只计五条','按唯一判断计数。把到达同一节点的两条路径分别计数会夸大影响，把两条路径合并为一条则可能过早放行。'],['测试验证了什么','六个固定种子构造 267 条关系，累计 338 次应标记、190 次应排除，未见漏标或误标。这里包含重复观察，无法代表真实项目的依赖登记完整率。']]},
 answers:{name:'正文冲突',title:'只改写法，为什么有时会被拦下？',intro:'九组输入各给出四种答复。这里以合成的 Orion 为例，完整原文同时给出验证集 93% 和测试集 86%。每一步的计数都来自整组九例。',map:'answers',mode:'report',
 rows:[
 ['先看正确事实','正确对照','把测试集的准确率写入结构化事实，引用完整原文。九组正确对照都能交付。',['事实字段','Orion 在测试集的准确率为 <mark class="good">86%</mark>。',[['9 / 9','旧版交付'],['9 / 9','新版交付']]]],
 ['把验证集数字写给测试集','事实错配','引文中的确有 93%，但它属于验证集。系统能明确辨认对象和两个分数时，要求重新核对数据划分。',['可疑事实 · 原文仍正确','Orion 在测试集的准确率为 <mark>93%</mark>。',[['2 / 9','旧版退回'],['6 / 9','新版退回']]]],
 ['正文错，事实却对','同答冲突','同一条回答中的两处数字互相冲突。完整原句可以直接支持事实字段，错误反馈指向正文。',['正文和结构化事实','正文写 <mark>93%</mark>，事实写 <mark class="good">86%</mark>，两处都指测试集。',[['0 / 9','旧版退回'],['6 / 9','新版退回']]]],
 ['只保留自由正文','仍会漏检','没有绑定事实的情况下，单独一段文字仍能以讨论形式交付。不能把一条讨论显示出来理解为每句话都有依据。',['自由正文 · 无事实字段','即使写错成 <mark>93%</mark>，也没有进入同一答复内的事实对照。终端后来增加了部分单句的出处提醒，提醒不会把讨论变成已核验事实。',[['9 / 9','旧版讨论'],['9 / 9','新版讨论']]]],
 ['再看没有退回的三例','补证与复核','原文只有验证集分数时，不能推出测试集一定不同。分组升降方向与不同划分的 F1 分数也仍有漏检。',['保留失败 · 分开解释','缺证时请求补证，明确错配时退回。只看退回条数，无法推断系统已经验证全部回答。',[['6','新版退回'],['3','仍交付']]]]],
 facts:[['真实执行范围','直接提交定向答复，经过校验、会话持久化和审计读取。8 组合成、1 组公开开发集例句，未测真实模型生成。'],['在面试中再追一步','先说引文逐字匹配能保证什么，再举一个相同数字属于另一数据划分的反例。最后说明多条事实、长段落和复杂表格还要怎么测。']]},
 matrix:{name:'跨论文比较',title:'人工改成 40 轮，重启后还在吗？',intro:'三次启动同一临时库。四篇论文由脚本合成，实际运行终端、入库、提取、人工修订和回查。点选各步核对表格的变化。',map:'matrix',mode:'report',
 rows:[
 ['三篇论文建表','第一次启动','对甲、乙、丙提取数据划分、训练轮数、总体准确率和各类准确率均值。丙只说明了划分。',['重算全部单元格','三个缺项均显示未提取，空缺没有当成零。',[['3 篇','论文'],['12 格','重算'],['0 格','复用']]]],
 ['回查乙的 OA','核对表头','乙的表中，基线 OA 是 99.9%，目标方法 OA 是 84.1%。单看数字大小会选错行。',['回切两处依据','表头标明指标和单位，目标方法行标明数字属于谁。',[['84.1%','目标 OA'],['76.3%','目标 AA']]]],
 ['甲出现两个轮数','修订预览','第一页训练了 20 轮。第二页说明最终运行是四十轮。伪造的摘录被拒，正确的摘录进入人工预览。',['预览还没写入','先重新打开单元格，看当前值是否仍是原候选。',[['20 轮','当前值'],['40 轮','待确认']]]],
 ['确认并重新回查','人工第一版','保存后，修订详情可以分别回查两页原文。重复使用相同的确认指令被拒。',['保留两处来源','系统核对摘录位置，选择最终运行作为结论仍由研究者负责。',[['20 轮','原候选'],['40 轮','人工值'],['1 版','已保存']]]],
 ['补入第四篇丁','第二次启动','丁的划分为 B，训练 60 轮，OA 为 82.5%。甲仍是人工 40 轮。筛选划分 A 后只剩甲、丙。',['增量提取','仅对新论文提取四列。划分分组没有为方法作优劣排名。',[['4 格','重算'],['12 格','复用'],['2 篇','划分 A']]]],
 ['再次打开临时库','第三次启动','四篇论文都还在。甲的修订详情与首次保存后逐字一致，范围受限时尝试提交的第二版未写入。',['核对存储和权限','三次启动合计核对 24 个观察点，未测端到端耗时变化。',[['0 格','重算'],['16 格','复用'],['40 轮','甲的值']]]]],
 facts:[['在哪一步能否定“自动结果一定准确”','同一篇的初始设置和最终运行不同。找到一个真实数字，仍可能把它归给错误的实验阶段。'],['如果改为真实论文','先确定要比较的目标、划分和监督信息。换一种版式还要另验解析。合成终端回放不能给出真实论文的准确率。']]},
 dispatch:{name:'派发撤权',title:'发出开始通知后，模型真的收到了吗？',intro:'在临时数据库中固定触发时机，用记录模型数实际入口调用。前两项比较修复前后，后三项分别在等待会话写锁时改变条件。',map:'dispatch',mode:'report',
 rows:[
 ['首轮通知中更正','版本改变','程序已备好旧输入包，通知回调更正手记。复查原版本会阻止派发。',['模型尚未被调用','第一次请求也能被拦住。',[['1 次','修复前'],['0 次','复测']]]],
 ['第二次通知时撤权','更改授权','第一次请求已经收到工具提议，第二次准备带历史和回执发送时，用户偏好授权被撤回。',['累计入口次数','保留已完成的一次，只拦下第二次。',[['2 次','修复前'],['1 次','复测']]]],
 ['等待写锁时撤权','来源失效','另一连接先持有会话库写锁。确认派发者开始等待后，撤回资料授权，再让出会话写锁。',['重新检查授权','取得锁后复查，未发出的预留可释放。',[['0','实际调用'],['0','模型轮数'],['0','残留预留']]]],
 ['等待写锁时到期','执行权过期','即使没有新持有人，也不能用已过期的租约派发新请求。普通保存已有回执不延长过期的租约。',['写回与派发分开','允许保存已有结果的条件比派发新动作宽。',[['0','实际调用'],['0','模型轮数'],['0','残留预留']]]],
 ['等待写锁时被接管','持有人变化','另一个执行者接管会话。旧执行者不能提交新计数，更不能覆盖新执行者的状态。',['核对 owner','旧执行者只能释放确定尚未发出的那笔预留。',[['0','实际调用'],['0','模型轮数'],['0','残留预留']]]]],
 facts:[['如何复现竞争','用同步信号确认派发者已经开始等锁，再修改条件并提交。仅在请求前随意加一段延时，可能根本碰不到这个窗口。'],['还有哪些风险','先锁会话，再按需锁定项目和资料，复核后保持到本地派发提交或回滚。锁在外部调用前释放。提交后撤权不能取消该次派发，远端是否完成还需回执。']]},
 delivery:{name:'进度断线',title:'两次读取之间，刚好有人提交了终态',intro:'在同一任务上对照两种查询次序。取自本地网页接口交错测试，序号 40 到 43 用于演示，并非现场日志。',map:'delivery',mode:'report',
 rows:[
 ['页面记得 40','断线','任务甲的进度已读到 40。任务乙接着写了 41 和 42。甲的浏览器重连，只能读取甲的事件。',['续读游标','Last-Event-ID 优先，缺省时才取 after。',[['40','已显示'],['甲','当前任务']]]],
 ['反例先取事件','旧次序','先读取甲的尾部，没有新事件。此刻另一个连接同时提交甲的结束状态和事件 43。',['两个查询之间','读到空列表之后，事件 43 才写入。',[['0 条','列表长度'],['43','新事件']]]],
 ['再查状态就退出','可能漏尾部','此时读到甲已经完成。假如直接发送结束信号，页面将缺少最后一条进度。',['提前退出','状态和事件同事务提交，仍不能保证两次读取看到同一时刻。',[['40','页面最后一条'],['43','实际最后一条']]]],
 ['改成先看状态','当前次序','回到最初的交错。若先看到甲仍在运行，再读取事件后还会轮询。43 本次没有读到，下次也能补齐。',['观察运行中','任务乙的 41、42 不会发给甲。',[['40','原游标'],['43','甲的下一条']]]],
 ['结束前送完尾部','完成','若本次查询已看到终态，同一事务里的结束事件也已经提交。先送完游标后的本任务事件，再以结束信号收尾。',['只恢复展示','重连没有触发新研究任务。',[['43','页面最后一条'],['0','新增模型调用']]]]],
 facts:[['先查哪个编号','事件序号跨任务共享，不一定连续。按任务与大于游标两个条件筛选。重新拉取进度和重跑任务属于不同操作。'],['验证范围','此处演示本地 ASGI 与 SQLite 的读取次序。公网代理断开、真实掉电和供应商重试需要额外验证。']]},
 roles:{name:'独立反查',title:'清单里有反例，反查角色却没读到',intro:'先看一对合成的相反条件，再看开发组的汇总。阅读与反查由规则执行，所有方案都受检索和字符预算限制。',map:'roles',mode:'report',
 rows:[
 ['独立阅读','合成对照','两段分别说明干燥时改善、潮湿时没有改善。独立分工允许反查再次读到阅读角色找到的片段。',['同一方法，条件不同','独立反查单独找到潮湿条件的那段。',[['2 段','合并命中'],['1 段','反查命中']]]],
 ['预留已读片段','方案 B','B 排除已分配给阅读角色的片段，再要求候选命中问题词。两段都被阅读角色先选走。',['合并结果相同','反查没有材料可读。',[['2 段','合并命中'],['0 段','反查命中']]]],
 ['比较同长清单','426 道标注题','459 题逐题截到五路相同的摘录数，每路共 1,675 条。其中 426 题提供 928 段标注依据。',['出处覆盖','相对独立分工，B 多命中 21 段。',[['233','独立分工'],['254','方案 B']]]],
 ['只看双角色题','443 题','换一个分母，统计反查角色完全没有候选的题数。B 的覆盖增益伴随更多空分支。',['独立反查成本','即使反查读到材料，也要另核对它能否推翻主张。',[['3 / 443','独立分工'],['30 / 443','方案 B']]]],
 ['实体名也会误导','合成干扰','问题与无关论文都出现相同的性能词，五种方法都可能错选另一对象的段落。',['词项命中不足以确认实体','覆盖、独立性和事实支撑需要分别报告。',[['5 / 5','误命中方案数'],['未测','最终回答质量']]]]],
 facts:[['为何先对齐长度','清单越长越有机会覆盖更多段。比较时按题截到五路最小条数，仍没有对齐每路字数和耗时。'],['能否切换默认方案','保留独立反查有助于观察另一角色是否单独发现反例。B 值得继续测补充阅读。开发组上的覆盖增量无法证明通用收益。']]},
 lineage:{name:'来源失效',title:'删掉依据后，原判断可以重新发送吗？',intro:'以合成项目中的决策为例。对照模型假设和人工原文摘录，再看同一条目恢复旧正文、跨分支复制和本地诊断。',map:'lineage',mode:'report',
 rows:[
 ['两种判断','建立对照','甲决策登记过模型生成的假设，乙只关联人工摘录的原文。假设两边当前都有效且没有其他限制。',['先看登记的依据','本地材料能否供下一次回答使用，取决于来源、版本和当前授权。',[['模型假设','甲依据'],['人工摘录','乙依据']]]],
 ['都移除关联','正文未变','模型来源的原判断仍需复核。人工摘录没有引入这条限制，其他检查通过后可以预览。',['移除关系后再核验','历史版本仍能显示同一判断曾经依赖什么。',[['待复核','甲'],['可预览','乙']]]],
 ['甲先改再还原','恢复旧文','在同一条目修订成新的判断又恢复原文，不能仅因为版本号变大就认为它已经变成独立判断。',['同一条目与同一正文','手工另建的记录没有这条自动关联，仍要人工核实。',[['待复核','原文还原'],['保留','版本历史']]]],
 ['复制到研究分支','沿版本追踪','复制时记下来源和目标的版本。副本没有自动继承原会话的用户资料授权，旧库无法确认时保守处理。',['跨分支复核','历史库若两边恰好独立写出相同正文，保守判断也可能误拦。',[['不转授','用户资料'],['需核验','来源版本']]]],
 ['在终端查原因','本地诊断','用 /project explain 加条目编号，沿失效链找到上游。只显示必要编号、版本和原因，再决定是否重新提问或修订判断。',['诊断不改变授权','一次最多展示 48 条关系，截断会说明。',[['0','模型请求'],['不展示','手记正文']]]]],
 facts:[['复核时做什么','原模型输入已经过期时，重新提问并采纳新结果。人工关系缺失时检查同一来源是否仍有效，或独立核实材料后修订判断。'],['什么会漏掉','程序沿登记关系和可识别的副本追踪。把相同意思改写成一条新手记，程序无法据此确认它是否来自旧判断。']]},
 case:{name:'研究判断',title:'亲手复核一次“提升 2 个百分点”',intro:'合成实验日志，F1 取 0 到 100。分数和决策由脚本预设，配对、规划与依赖更新通过项目程序执行。进入最后一步后，可以自己改一个数再算一遍。',map:'case',
 rows:[
 ['先看两个数字','脚本设值','同一数据版本、验证划分和种子，候选高 2 个百分点。先别下结论，观察训练轮数是否相同。',['原始记录','基线 50 轮，候选 100 轮','+2','表面差值']],
 ['只给 50 轮预算','产品规划','程序找到两个缺项。其中一项需要从头跑 100 轮，另一项只需 50 轮。先补后者，只解决种子 7。',['缺少同条件对照','补候选 50 轮，暂缓基线 100 轮','0 对','原可比记录']],
 ['加入另外两个种子','产品统计','脚本额外添加种子 8、9 的四行。固定 50 轮并按种子配对，差值 +1、0、−1，样本标准差为 1。最初的 100 轮候选单列。',['同轮配对','三对配齐，均值为零不能推断等效','0','平均差']],
 ['记录判断与决策','人工设定','脚本模拟研究者登记六条配对记录并关联判断。三对平均差为零，先不替换基线。还登记一条独立判断，用来检查影响范围。',['三项判断','平均差为零 → 暂不替换基线。另保留验证划分。','0 / 3','待复核']],
 ['先预览，不确认','产品预览','脚本把种子 9 的候选 F1 从 80 改为 83。产品提示拟停用一条旧来源。尚未确认时，项目中的六条来源都仍然有效。',['只改日志','1 / 6 条来源拟停用，项目尚未改变','0 / 3','待复核']],
 ['确认后重开项目','产品核查','确认停用原记录后，判断与决策进入待复核，独立项保持有效。另行重读新日志时平均差为 +1。拖动滑块，练习解释单一数值对均值的影响。',['新日志重算','旧版仍可回查，更新依据需人工确认','2 / 3','待复核']]],
 facts:[['计算方法','同一种子的候选 F1 减去基线 F1，再把三个差值相加除以 3。这里的数字只用来验证程序。实际是否值得替换还要看样本量、随机波动和成本。'],['练习与实测分开','原日志实测种子 9 的候选值为 80，更正为 83。滑块仅在浏览器内做算术推演，不更改项目、不重新运行实验，也不会触发模型请求。']]},

 trace:{name:'错引修订',title:'原文是 12 轮，为什么草稿写成了 21 轮？',intro:'合成论文与脚本模型，真实执行图、MCP 子进程和临时数据库。逐步观察草稿、证据与归档的变化。',map:'agent',
 rows:timeline.map(([title,who,lane,count,status,detail,n],i)=>[title,n,detail,[[count,'消息数'],[i<2?0:1,'证据数'],[i===11?'已写入':'未写入','最终答案']],i]),
 facts:[['运行边界','10 个业务节点、9 次中间调度、21 个同步检查点。一次搜索与一次原文回读通过 MCP，其余两次 respond 为内部动作。'],['复习重点','第 7 步发现问题，第 10 步会话进入 ready，第 11 步运行时完成归档。图执行通过和最终写入是两个观察点。']]},
 evidence:{name:'引用反例',title:'只改一处，看看错误能否被发现',intro:'逐一切换五组受控输入。原文写明 Cobalt 训练 12 轮，并排除了湿润子集。',map:'retrieval',
 rows:[
 ['对照 · 摘录正确','交付','范围正确、原文逐字匹配，正文也说训练了 12 轮。',['Cobalt 训练了 12 轮。','12 轮','通过','通过']],
 ['抄错原文','拒绝','结论写对了，但摘录不在原文中，触发 quote_mismatch。',['Cobalt 训练了 12 轮。','21 轮','拒绝','拒绝']],
 ['只改结论','拒绝','旧版接受了正确引文配错误数字。补充有限的单段事实规则后，能够识别这个明确的训练轮数冲突。',['Cobalt 训练了 21 轮。','12 轮','通过','拒绝']],
 ['颠倒条件','拒绝','原文明确排除了湿润子集，结论反而声称用它训练。明确排除与没有提到的情况要分开。',['训练使用了湿润子集。','排除了湿润子集','通过','拒绝']],
 ['越过论文范围','拒绝','只允许访问 P1。即使向草稿注入 P2 的有效片段，最终范围检查还会拒绝。',['用另一篇论文支撑结论。','来自未授权 P2','拒绝','拒绝']]],
 facts:[['如何解读','界面将证据译为中文并压缩展示。五组走真实校验节点，修复前 3 组交付，修复后仅正确对照交付。'],['仍会漏检','后来补上了部分明确的划分和对象错配检查，复杂分组与自由正文仍可能漏掉。查看正文冲突回放。']]},
 privacy:{name:'记忆授权',title:'预览之后有人改了手记，还能发吗？',intro:'用两个合成项目和记录模型，核对每次请求带入了哪些内容。下列情形来自不同阶段，并非同一条连续会话。',map:'memory',
 rows:[
 ['首次跳过','无手记','只发出当前问题，新候选没有附加到消息中。',['静置 3 小时','首次跳过','不含手记']],
 ['确认后再跳过','含旧历史','本轮没有追加新手记，但此前确认的三小时记录仍可能从会话历史返回。',['静置 3 小时','已确认过一次','历史含 3 小时']],
 ['预览后更正','0 次请求','原记录被修订为六小时。发送前重新检查预览版本，旧预览失效，不自动替用户同意新版。',['静置 3 小时','已改为 6 小时','阻止发送']],
 ['重开并确认','仅新版','重开会话，重新确认有效内容。本次请求只见六小时的新标记。',['静置 6 小时','确认新版','仅含 6 小时']],
 ['预览后撤回','0 次请求','发送前条目已撤回，本次没有模型请求。重开后已撤回内容也不能重新进入候选。',['静置 6 小时','条目撤回','阻止发送']]],
 facts:[['只排除旧记录','/no-memory 限制本轮历史，仍能按权限查论文。真实记录显示历史回查被拒，文献读取一次。'],['只用当前消息','/only 还会阻止新取证。记录模型提出读取请求后，实际文献读取次数为零。下一轮限制解除。']]},
 budget:{name:'用量对账',title:'模型断线了，预留的 400 还能花吗？',intro:'本轮上限 500，会话上限 600。每次都重新打开 SQLite 核账，迟到的用量由实验主动补报。',map:'recovery',
 rows:[
 ['为第一笔预留 400','reserved','实际消耗还未知。先占用预算，完成提交后还要通过派发复核才能请求模型。',[0,400]],
 ['第一笔断线','unknown','捕获断线并执行未知用量结算。未收到 usage 不能直接按零处理。进程硬退出还有可能停留在 reserved。',[0,400]],
 ['为第二笔申请 100','reserved','本轮可用额度刚好有 100，第二笔预留成功。此时全部用量都待确认。',[0,500]],
 ['第二笔实际使用 60','settled','第二笔改记实际用量 60，第一笔未知，仍保留预估的 400。合计占用 460。',[60,400]],
 ['第一笔补报 250','settled','按原请求编号补录可信回执，第一笔占用从 400 改为 250。最终合计为 250 加 60，共 310。',[310,0]]],
 facts:[['为什么先记账','同一持有人有两个线程，各申请 80，限额 100。读写分开时两笔都通过。把核对和写入放进同一事务后，复测占用 80。'],['哪些情况还不清楚','未模拟供应商自动对账。网络请求一旦送达，本地撤销无法证明远端没有发生消耗。']]}
};
let exp='trace',step=0;
function pills(items,selected,asLink=false){
 return '<div class="pills">'+items.map(([id,name])=>asLink?link(id,name,selected===id?'picked':''):button(name,'filter',id,selected===id?'picked':'')).join('')+'</div>';
}
const reviewCases=[
 ['已登记依赖，确认保存新意见',false,'登记关系生效，决策待复核。追问的第一包没有旧回答，历史检索返回 0 条，按旧编号回读也被拒绝。'],
 ['已登记依赖，只预览新意见',true,'预览没有改动已保存的意见。第一包仍有旧回答，历史检索能找到 1 条，工具回执也可读回。'],
 ['没有登记依赖，确认保存新意见',true,'新意见已经生效，但这项决策没有登记该依赖。第一包仍有旧回答，历史检索能找到 1 条，工具回执也可读回。']
];
function reviewExercise(){
 const options=reviewCases.map(([name],i)=>'<label><input type="radio" name="reviewCase" value="'+i+'" '+(i?'':'checked')+'><span>'+name+'</span></label>').join('');
 return '<fieldset class="picking"><legend>选一个场景</legend>'+options+'<strong>追问时，模型收到的第一条请求还带旧回答吗？</strong><div class="btnRow">'+button('仍然带着','predictReview','yes')+button('已经排除','predictReview','no')+'</div><output id="reviewResult" aria-live="polite"></output></fieldset>';
}
function predictReview(value){
 const [,visible,reason]=reviewCases[Number($('input[name="reviewCase"]:checked').value)];
 const answer=$('#reviewResult'),hit=(value==='yes')===visible;
 answer.className=hit?'correct':'attention';
 answer.textContent=(hit?'判断正确。':'再看一次生效条件。')+reason;
}
function archiveExercise(){
 return '<fieldset class="picking"><legend>旧回执已离开窗口，能再读吗？</legend><label><input id="archivedTurn" type="checkbox" checked><span>整轮归档包含这条回执</span></label><label class="revised"><input id="changedSource" type="checkbox"><span>手记已更正或偏好已撤回</span></label><output aria-live="polite" id="archiveResult"></output></fieldset>';
}
function refreshArchive(){
 const complete=$('#archivedTurn').checked,changed=$('#changedSource').checked,output=$('#archiveResult');
 const allowed=complete&&!changed;
 output.className=allowed?'correct':'blocked';
 output.textContent=!complete?'拒绝回读。单条记录还在，无法核验完整来源。旧版此时仍会返回正文。':changed?'拒绝回读。已找到原轮次，但原来的来源已失效。':'允许回读。返回核验过的原文，并记录所依赖的来源。';
}
const exampleNotes=['室内测距，预留 5 米校准段','两种场地都使用蓝色设备箱','露天测距，预留 18 米校准段'];
let noteOrder=[],noteChanged=false,cueHit=-1;
function choiceExercise(){
 const list=exampleNotes.map((s,i)=>'<label><input type="checkbox" name="note" value="'+(i+1)+'" '+(noteOrder.includes(i+1)?'checked':'')+'><span><b>'+(i+1)+'</b> '+s+'</span></label>').join('');
 return '<fieldset class="picking"><legend>露天和室内各要预留多长校准段？</legend>'+list+'<p class="choicePreview" aria-live="polite"></p><label class="revised"><input id="changed" type="checkbox" '+(noteChanged?'checked':'')+'><span>预览后，第 3 条已更正</span></label><div class="btnRow">'+button('模拟确认','checkPicks','','cta')+button('清空','clearPicks')+'</div><output id="pickResult" aria-live="polite"></output></fieldset>';
}
function refreshChoice(confirm=false){
 const output=$('#pickResult');
 if(!output)return;
 const selected=n=>noteOrder.includes(n);
 const ready=noteOrder.length>0;
 const preview=noteOrder.map(n=>exampleNotes[n-1]).join(' → ');
 $('.choicePreview').textContent=ready?'选中顺序 '+noteOrder.join(',')+'　·　'+preview:'勾选候选，按你的顺序预览。';
 $('[data-a="checkPicks"]').disabled=!ready;
 $('#changed').disabled=!selected(3);
 output.textContent='';output.className='';
 if(!confirm||!ready)return;
 if(noteChanged&&selected(3)){
  output.className='blocked';output.textContent='整批拦截。第 3 条已更正，其他记录也不单独发送。请重新获取手记再确认。';return;
 }
 const missing=[!selected(3)?'露天':'',!selected(1)?'室内':''].filter(Boolean);
 const extra=selected(2);
 output.className=extra||missing.length?'attention':'correct';
 output.textContent='模拟请求包含 '+noteOrder.join(',')+'。'+(missing.length?'遗漏了'+missing.join('和')+'的距离。':'两种场地的距离都齐了。')+(extra?'第 2 条只讲颜色，可以省去。':'')+'练习未联网。';
}
document.addEventListener('change',event=>{
 const el=event.target;
 if(el.name==='reviewCase'){$('#reviewResult').textContent='';$('#reviewResult').className='';return}
 if(el.id==='archivedTurn'||el.id==='changedSource'){refreshArchive();return}
 if(el.id==='pathSelect'){refreshPath();inspect(-1);updateZoom(1);return}
 if(el.id==='labSelect'&&Object.hasOwn(experiments,el.value)){location.hash='lab-'+el.value;return}
 if(el.name==='note'){
  const id=Number(el.value);
  noteOrder=noteOrder.filter(n=>n!==id);
  if(el.checked)noteOrder.push(id);
  if(!noteOrder.includes(3))noteChanged=false;
  $('#changed').checked=noteChanged;
  refreshChoice();
 }else if(el.id==='changed'){noteChanged=el.checked;refreshChoice()}
});
function seedExercise(){
 const hit=(index,model)=>'<button type="button" aria-label="选择模型 '+model+' 的 seed" aria-pressed="'+(cueHit===index)+'" data-a="chooseCue" data-v="'+index+'">seed</button>';
 return '<div class="sourceLine"><span>试着点选原文中的 seed</span><div>Model A uses '+hit(0,'A')+' 7. Model B uses '+hit(1,'B')+' 42.</div><output id="cueResult" aria-live="polite"></output></div>';
}
function renderCue(){
 const out=$('#cueResult');if(!out)return;
 $$('[data-a="chooseCue"]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.v)===cueHit)));
 out.textContent=cueHit<0?'两个单词相同，模型和坐标各不相同。':cueHit===0?'[13, 17)　模型 A 取 7。再试试第二处。':'[34, 38)　模型 B 取 42。旧线索误指模型 A 的 7。';
}
function labSwitch(id){
 const list=Object.entries(experiments);
 const options=list.map(([key,lab])=>'<option value="'+key+'" '+(key===id?'selected':'')+'>'+lab.name+'</option>').join('');
 return '<label class="labChoose">换回放<select id="labSelect">'+options+'</select></label>'+pills(list.map(([k,v])=>['lab-'+k,v.name]),'lab-'+id,true);
}
function labPage(id){
 noteOrder=[];noteChanged=false;cueHit=-1;
 exp=id;step=0;const lab=experiments[id];
 main.innerHTML='<div class="room">'+intro('执行回放',lab.title,lab.intro,lab.tag||'本地实验记录')+'<div class="tabs labTabs">'+labSwitch(id)+link(lab.map,'图解 · '+byId[lab.map].short)+'</div><section class="white stage"></section><section class="white compactList">'+lab.facts.map(([k,v])=>'<div><h3>'+k+'</h3><p>'+v+'</p></div>').join('')+'</section><div class="between pageFoot">'+link('overview','返回图谱')+link('drill','面试练习','cta')+'</div></div>';
 renderLab();
}
const values=items=>'<div class="values">'+items.map(([n,k])=>'<div>'+k+'<strong>'+n+'</strong></div>').join('')+'</div>';
function caseDisplay(data){
 const [tag,explain,n,key]=data;
 const header='<span class="routeLabel">'+tag+'</span>';
 if(step<2)return header+'<div class="figures"><strong>80<small>基线　50 轮</small></strong><span>→</span><strong>82<small>候选　100 轮</small></strong></div><blockquote>'+explain+'</blockquote>'+values([[n,key],[step===0?'种子 7':'1 / 2',step===0?'同一验证集':'可补的缺项']]);
 if(step===3||step===4)return header+'<blockquote>'+explain+'</blockquote>'+values([[n,key],['6 / 6','有效来源']]);
 const rows=[['7',80,81],['8',79,79],['9',81,step===2?80:83]];
 const table='<table class="caseTable"><thead><tr><th>种子</th><th>基线</th><th>候选</th><th>差值</th></tr></thead><tbody>'+rows.map(([seed,b,c])=>'<tr><th>'+seed+'</th><td>'+b+'</td><td>'+c+'</td><td>'+signed(c-b)+'</td></tr>').join('')+'</tbody></table>';
 if(step===2)return header+table+values([['3 / 3','可比种子'],[n,key]]);
 return header+table+'<div class="caseControl"><label for="seed">推演　种子 9 的候选 F1 <b id="seedValue">83</b></label><input type="range" id="seed" min="76" max="86" step="1" value="83"><div class="between"><span>三对平均差</span><output id="mean" for="seed">+1 个百分点</output></div><div class="btnRow">'+button('原值 80','seed',80)+button('更正值 83','seed',83)+'</div></div><small>实测有 2 / 3 项待复核。滑块只改变上方算例。</small>';
}
function signed(value){
 return (value>0?'+':'')+Number(value.toFixed(2)).toString().replace('-','−');
}
function showSeed(v){
 const n=Math.min(86,Math.max(76,Number(v)));
 $('#seed').value=String(n);$('#seedValue').textContent=n;
 const cells=$$('.caseTable tbody tr:last-child td');
 cells[1].textContent=String(n);cells[2].textContent=signed(n-81);
 $('#mean').textContent=signed((1+0+n-81)/3)+' 个百分点';
}
document.addEventListener('input',event=>{if(event.target.id==='seed')showSeed(event.target.value)});
function impactDisplay([version,pending,disabled,summary]){
 const names={A:'实验一',B:'实验二',C:'反面证据',H:'研究判断',L:'左路',R:'右路',J:'合并判断',T:'后续行动',S:'对照决策'};
 const color=id=>disabled&&id==='A'?'off':pending.includes(id)?'check':'ok';
 const stateName={off:'停用',check:'待复核',ok:'无标记'};
 const nodes=Object.entries(names).map(([id,name])=>'<div class="'+color(id)+'"><b>'+id+'　'+name+'</b><small>'+stateName[color(id)]+'</small></div>').join('');
 return '<span class="routeLabel">H · '+version+'　/　待复核 '+pending.length+' 条</span><div class="tagGrid">'+nodes+'</div><p>'+summary+'</p>';
}
function renderLab(){
 const rows=experiments[exp].rows;
 const [name,label,desc,data]=rows[step];let demo='';
 if(experiments[exp].mode==='impact'){demo=impactDisplay(data)}else if(experiments[exp].mode==='report'){
  demo='<span class="routeLabel">'+data[0]+'</span><blockquote>'+data[1]+'</blockquote>'+values(data[2]);
  if(exp==='review'&&step===0)demo=reviewExercise()+demo;
  if(exp==='archive'&&step===0)demo=archiveExercise()+demo;
  if(exp==='picknotes')demo=choiceExercise()+demo;
  if(exp==='checkcell'&&step<2)demo=seedExercise()+demo;
 }else if(exp==='case'){
  demo=caseDisplay(data);
 }else if(exp==='trace'){
  demo='<span class="routeLabel">合成问题　/　Cobalt 训练了多少轮？</span><blockquote>'+(step<2?'尚未取得证据':step===2?'P1 / C1 · 已命中':step===3?'已命中 C1，等待回读':'Cobalt was trained for <mark class="good">12</mark> epochs.')+'</blockquote><div>'+(step<5?'等待提出草稿':step<7?'第一份草稿　<mark>21 轮</mark>':step===7?'校验反馈　<mark>quote_mismatch</mark>':'第二份草稿　<mark class="good">12 轮</mark>')+'</div>'+values(data);
 }else if(exp==='budget'){
  const used=data[0]+data[1];demo='<span class="routeLabel">会话总占用　/　上限 600</span><h2>'+used+' Token</h2><div class="budgetMeter"><i style="width:'+data[0]/6+'%"></i><i style="width:'+data[1]/6+'%"></i></div><div class="guideCaption">蓝色为已结算，橙色为待确认</div>'+values([[data[0],'已结算'],[data[1],'待确认'],[500-used,'本轮剩余']]);
 }else if(exp==='privacy'){
  demo='<span class="routeLabel">原预览</span><blockquote>'+data[0]+'</blockquote><h3>'+data[1]+'</h3><div>模型输入　<strong>'+data[2]+'</strong></div>';
 }else{
  demo='<span class="routeLabel">模拟草稿 · 中文简述</span><blockquote>'+data[0]+'</blockquote><div>引文信息　<strong>'+data[1]+'</strong></div>'+values([[data[2],'修改前'],[data[3],'修改后']]);
 }
 $('.stage').innerHTML='<article><div class="between"><span class="tag">'+(exp==='trace'?'第 '+step+' 步':(exp==='case'?'步骤 ':'情形 ')+(step+1)+' / '+rows.length)+'</span><span class="tag">'+label+'</span></div><h2 class="tileTitle">'+name+'</h2><p aria-live="polite">'+desc+'</p><div class="steps">'+rows.map((r,i)=>button(String(i+(exp==='trace'?0:1)),'step',i,i===step?'picked':'',r[0])).join('')+'</div><div class="btnRow">'+button('上一步','step',step-1,'regular','',step===0)+button(step===rows.length-1?'从头回放':'下一步','step',(step+1)%rows.length,'cta')+'</div></article><div class="demoField">'+demo+'</div>';
 if(exp==='archive'&&step===0)refreshArchive();
 if(exp==='picknotes')refreshChoice();
 if(exp==='checkcell')renderCue();
}
let drill='oral',filter='all',timing=null,seconds=40;
function stopTimer(){clearInterval(timing);timing=null}
function timerPaint(){
 const c=$('.clock');if(!c)return;
 c.textContent='00:'+String(seconds).padStart(2,'0');
 $('[data-a=startTimer]').textContent=timing?'暂停':seconds===0?'再来一次':seconds===40?'开始计时':'继续';
 if(seconds===0)c.style.color='#ab491a';else c.style.color='';
}
function startTimer(){
 if(timing){stopTimer();timerPaint();return}
 if(!seconds)seconds=40;
 const end=Date.now()+seconds*1000;timing=setInterval(()=>{
  seconds=Math.max(0,Math.ceil((end-Date.now())/1000));
  if(!seconds)stopTimer();timerPaint();
 },200);timerPaint();
}
function marked(i){return drill==='oral'?state.marked.includes(i):state.answers[i]!==undefined}
function rating(i){return !marked(i)?'':drill==='oral'||quiz[i].answer===state.answers[i]?'done':'wrong'}
function filtered(){
 return (drill==='oral'?oral:quiz).map((q,i)=>[q,i]).filter(([q,i])=>filter==='all'||filter===q.role||(filter==='wrong'&&rating(i)==='wrong'));
}
function drillPage(mode){
 drill=mode;filter='all';
 main.innerHTML='<div class="room">'+intro('面试练习','把架构讲给面试官听','每组各含 9 道 Agent 和 9 道后端题。先用自己的话讲，再看示范。请按实际参与的部分说明个人贡献。')+
 '<div class="tabs">'+pills([['drill','限时口述'],['quiz','情景自测']],drill==='oral'?'drill':'quiz',true)+'<div id="filters"></div></div><div class="deck"></div></div>';renderDrill();
}
function renderDrill(reset=true){
 if(reset){stopTimer();seconds=40}
 const isOral=drill==='oral',key=drill+'Id',items=filtered();
 $('#filters').innerHTML=pills([['all','全部'],['Agent','Agent'],['后端','后端'],...(isOral?[]:[['wrong','错题']])],filter);
 if(!items.length){$('.deck').innerHTML='<article class="white"><h2>目前没有错题</h2><p>选择全部题目，继续完成未答的情景题。</p>'+button('查看全部','filter','all','link')+'</article>';return}
 let pos=items.findIndex(([q,i])=>i===state[key]);if(pos<0)pos=0;
 const [q,i]=items[pos];state[key]=i;save();
 const total=items.length,correct=items.filter(([,n])=>rating(n)==='done').length,seen=items.filter(([,n])=>marked(n)).length;
 const menu='<aside class="white"><h2>'+(isOral?'口述练习':'情景自测')+'</h2><p class="guideCaption">'+(isOral?'已练 '+seen+' / '+total:'已答 '+seen+' / '+total+'　答对 '+correct)+' </p><div style="margin-top:10px">'+meter(seen,total)+'</div><div class="picker">'+items.map(([,n])=>button(n+1,'pick',n,rating(n)+(i===n?' picked':''),'第 '+(n+1)+' 题'+(marked(n)?rating(n)==='wrong'?'，回答有误':'，已完成':''))).join('')+'</div><p class="guideCaption">进度仅保存在此浏览器。'+(isOral?'口述练习不录音。':'绿色为答对，红色为待复习。')+'</p>'+button(isOral?'清除口述记录':'清除自测记录','clearAsk','','link')+'</aside>';
 const selected=state.answers[i],answered=selected!==undefined;
 const oralContent='<div class="timebox"><div class="clock">00:40</div><div class="btnRow">'+button('开始计时','startTimer','','cta')+button('重置','resetTimer')+'</div></div>'+
 '<details><summary>口述示范</summary><p>'+q.a+'</p></details><details><summary>面试官追问</summary><p>'+q.follow+'</p><details><summary>回答提示</summary><p>'+q.hint+'</p></details></details>';
 const quizContent=isOral?'':'<div class="choices">'+q.choices.map((c,n)=>button('<b>'+'ABC'[n]+'</b>'+c,'answer',n,!answered?'':n===q.answer?'done':n===selected?'wrong':'')).join('')+'</div>'+(answered?'<div class="feedback '+rating(i)+'" role="status"><strong>'+(selected===q.answer?'答对了':'正确选项是 '+'ABC'[q.answer])+'</strong><p>'+q.why+'</p></div>':'');
 $('.deck').innerHTML='<article class="white"><div class="between"><span class="tag">'+q.role+'　/　'+(isOral?'口述':'情景')+'</span><span class="guideCaption">第 '+(i+1)+' 题</span></div><h2 class="tileTitle">'+q.q+'</h2>'+(isOral?oralContent:quizContent)+link(q.map,'回看图谱 · '+byId[q.map].short)+
 '<div class="between foot"><div class="btnRow">'+button('上一题','pick',items[Math.max(pos-1,0)][1],'regular','',pos===0)+button(pos===total-1?'回到首题':'下一题','pick',items[(pos+1)%total][1],'cta')+'</div>'+(isOral?button(marked(i)?'已练习':'标记练过','markOral','','regular'):'')+'</div></article>'+menu;
 if(isOral)timerPaint();
}
const actions={
 startPath:()=>{walk(Number($('#pathSelect').value)*5)},
 checkPicks:()=>refreshChoice(true),
 clearPicks:()=>{noteOrder=[];noteChanged=false;$$('.picking input').forEach(el=>{el.checked=false});refreshChoice()},
 predictReview,
 chooseCue:v=>{cueHit=+v;renderCue()},
 guide,contents,jump,walk,seed:showSeed,
 resetSearch:()=>{const input=$('#dialog').open?$('#dialog .query input'):$('#main .query input');input.value='';findTopics(input);input.focus()},
 close:()=>$('#dialog').close(),
 minus:()=>updateZoom(zoom/1.35),plus:()=>updateZoom(zoom*1.35),fit:()=>updateZoom(1),
 full:()=>toggleFull(!full),svg:downloadSVG,
 read:()=>{state.read=toggle(state.read,current);save();progress();say(state.read.includes(current)?'已标记学完':'已取消标记')},
 dismiss:()=>{inspect(-1);if(full)updateZoom(zoom)},
 list:showList,
 locate:v=>{$('#dialog').close();walk(v)},
 step:v=>{step=+v;renderLab()},
 filter:v=>{filter=v;renderDrill()},
 pick:v=>{state[drill+'Id']=Number(v);renderDrill();if(innerWidth<800)$('.tabs').scrollIntoView({block:'start'})},
 answer:v=>{const i=state.quizId;state.answers[i]=+v;save();if(filter==='wrong'&&quiz[i].answer===+v){filter='all'}renderDrill()},
 markOral:()=>{state.marked=toggle(state.marked,state.oralId);save();const opened=$$('.deck details').map(x=>x.open);renderDrill(false);$$('.deck details').forEach((x,i)=>{x.open=opened[i]})},
 startTimer,resetTimer:()=>{stopTimer();seconds=40;timerPaint()},
 clearAsk:()=>dialog('清除当前练习记录？','<p>将清除此设备上全部 '+(drill==='oral'?oral:quiz).length+' 道'+(drill==='oral'?'口述题的标记':'情景题的作答')+'，其他学习进度保留。</p><div class="btnRow" style="margin-top:18px">'+button('取消','close')+button('确认清除','clearYes','','cta')+'</div>'),
 clearYes:()=>{$('#dialog').close();if(drill==='oral')state.marked=[];else state.answers={};state[drill+'Id']=0;filter='all';save();renderDrill()}
};
function navigate(){
 stopTimer();if(full)toggleFull(false);
 $('#dialog').close();
 const [route,part]=(location.hash.slice(1)||'panorama').split('/');
 const position=route==='lesson' && /^[1-9][0-9]?$/.test(part)?Number(part)-1:-1;
 const lesson=lessons[position],id=lesson?lesson.id:route;
 current=order.includes(id)||id==='gallery'?id:id==='quiz'||id==='drill'?id:id==='lab'||(id.startsWith('lab-')&&Object.hasOwn(experiments,id.slice(4)))?id:'overview';
 const tab=order.includes(current)?'maps':current==='gallery'?'gallery':current.startsWith('lab')?'lab':'drill';
 const title=tab==='maps'?byId[current].short:tab==='gallery'?'全部大图':tab==='lab'?'执行回放':'面试练习';
 document.title='PaperTrail · '+title;
 $$('nav a').forEach(a=>{a.classList.toggle('active',a.dataset.tab===tab);if(a.dataset.tab===tab)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
 if(tab==='maps')graphPage(current);else if(tab==='gallery')galleryPage();else if(tab==='lab')labPage(current.slice(4)||'trace');else drillPage(current==='drill'?'oral':'quiz');
 if(lesson)showLesson(position);
 window.scrollTo(0,0);main.focus({preventScroll:true});
 const focusIndex=Number(part)-1;
 if(!lesson&&current===id&&Number.isInteger(focusIndex)&&focusIndex>=0){
  if(tab==='maps'&&focusIndex<byId[id].nodes.length)walk(focusIndex);
  if(tab==='lab'&&focusIndex<experiments[exp].rows.length){step=focusIndex;renderLab();$('.stage').scrollIntoView({block:'nearest'})}
 }
}
document.addEventListener('click',e=>{
 const a=e.target.closest('a');
 if(a?.classList.contains('skip')){e.preventDefault();main.focus();main.scrollIntoView({block:'start'});return}
 if(a&&a.hash){$('#dialog').close();if(a.hash===location.hash){e.preventDefault();if(a.hash.includes('/'))navigate();else window.scrollTo(0,0)}}
 const node=e.target.closest('.drawing [data-node]');
 if(node){if(!suppress){const n=+node.dataset.node;inspect(activeNode===n?-1:n);if(full)updateZoom(zoom)}suppress=false;return}
 const b=e.target.closest('button[data-a]');
 if(!b||b.disabled)return;
 const action=b.dataset.a,keyboard=e.detail===0;
 actions[action]?.(b.dataset.v);
 if(keyboard&&!b.isConnected)restoreFocus(action);
});
function restoreFocus(action){
 const target={walk:'.walkRow button:last-child',locate:'.walkRow button:last-child',step:'.stage .tileTitle',pick:'.deck .tileTitle',answer:'.feedback',markOral:'[data-a="markOral"]',filter:'#filters .picked',read:'#mark button',clearYes:'.deck .tileTitle',dismiss:'.bar [data-a="walk"]'}[action];
 if(!target)return;
 const el=$(target);
 if(el){if(el.tagName!=='BUTTON')el.tabIndex=-1;el.focus({preventScroll:false})}
}
document.addEventListener('touchcancel',()=>{pinch=null;drag=null;suppress=false});
document.addEventListener('keydown',e=>{
 if($('#dialog').open||e.target.matches('.query input'))return;
 const node=e.target.closest('.drawing [data-node]');
 if(node&&(e.key==='Enter'||e.key===' ')){e.preventDefault();suppress=false;inspect(+node.dataset.node);if(full)updateZoom(zoom);return}
 if(e.key==='Escape'){if(full)toggleFull(false);else if($('.drawing'))inspect(-1)}
 if(e.ctrlKey||e.metaKey||e.altKey)return;
 if($('.drawing')&&['+','=','-','0'].includes(e.key)){e.preventDefault();updateZoom(e.key==='0'?1:zoom*(e.key==='-'?1/1.35:1.35))}
 if(current.startsWith('lab')&&!e.target.matches('input,select')&&['ArrowLeft','ArrowRight'].includes(e.key)){
  e.preventDefault();step=Math.min(experiments[exp].rows.length-1,Math.max(0,step+(e.key==='ArrowLeft'?-1:1)));renderLab();restoreFocus('step');
 }
});
window.addEventListener('resize',()=>{if($('.scroller')){updateZoom(zoom);centerTopic()}});
window.addEventListener('hashchange',navigate);
$$('[data-icon]').forEach(el=>{el.innerHTML=icon(el.dataset.icon,19)});
$('#help').addEventListener('click',guide);
$('#dialog').addEventListener('close',()=>{if(!$('#dialog').open)$('#modalBody').replaceChildren()});
$('#dialog').addEventListener('click',e=>{if(e.target===$('#dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close()}});
navigate();
