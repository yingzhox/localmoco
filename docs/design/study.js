"use strict";
// Offline interaction study. All speech, permissions and model transfers are fixtures.
const $ = id => /** @type {HTMLElement} */ (document.getElementById(id));
const sheet = /** @type {HTMLDialogElement} */ ($("sheet"));
const designs = ["Iris", "Signal", "Folio", "Tide"];
const captions = ["Native sidebar", "Audio console", "Writer’s desk", "Command palette"];
const scenes = ["Settings", "In app", "Menu bar", "Setup"];
const states = ["Ready", "Listening", "Finishing", "Inserted", "Canceled", "No speech", "Mic blocked", "Can’t insert", "Protected app"];
const sections = ["Dictation", "Overlay", "Models", "Vocabulary", "Privacy"];
const languages = ["English", "Español", "Auto-detect", "中文 + English"];
const devices = ["MacBook Pro Microphone", "Studio Display", "AirPods Pro"];
const placements = ["Bottom center", "Top center", "Near cursor"];
const engines = [
  ["Parakeet-Redux", "0.6B · Core ML · 25 languages", 178],
  ["Moonshine v2", "Medium · ONNX · English only", 245],
  ["Qwen3-ASR", "Streaming · ONNX · Mixed languages", 410]
];
const cleaners = [["Qwen 3.5", "0.8B · Q4 · Local cleanup", 580], ["Gemma 4", "E2B · Q4 · Multilingual", 1300], ["Rules only", "Spacing and punctuation", 0]];
const icons = {
  mic:"M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0ZM5 10v2a7 7 0 0 0 14 0v-2M12 19v3",
  wave:"M3 10v4m4-9v14m5-17v20m5-16v12m4-8v4",
  overlay:"M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM9 16h6",
  models:"M12 2 2 7l10 5 10-5ZM2 12l10 5 10-5M2 17l10 5 10-5",
  book:"M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
  shield:"M12 2q4 3 9 3v6q0 7-9 11-9-4-9-11V5q5 0 9-3Zm-4 10 3 3 5-6",
  check:"m4 12 5 5L20 6", close:"M6 6l12 12M6 18 18 6", down:"m7 10 5 5 5-5",
  right:"m10 6 6 6-6 6", back:"m14 6-6 6 6 6", plus:"M12 4v16M4 12h16",
  keyboard:"M3 5h18q1 0 1 1v12q0 1-1 1H3q-1 0-1-1V6q0-1 1-1ZM6 9h.1m4 0h.1m4 0h.1m4 0h.1M6 12h.1m4 0h.1m4 0h.1m4 0h.1M8 15h8",
  globe:"M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0Zm10-10q-8 10 0 20 8-10 0-20ZM2 12h20",
  search:"M17 10a7 7 0 1 0-14 0 7 7 0 1 0 14 0Zm-2 5 6 6",
  grid:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  play:"M6 4v16l13-8z", stop:"M5 5h14v14H5z", timer:"M12 3a9 9 0 1 1-9 9 9 9 0 0 1 9-9Zm0 4v6l4 2",
  lock:"M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2Zm1 0V7a5 5 0 0 1 10 0v3m-5 4v3",
  tray:"M3 4h18v16H3zM3 9h18m-5-2.5h2", note:"M6 3h12q2 0 2 2v14q0 2-2 2H6q-2 0-2-2V5q0-2 2-2Zm2 5h8m-8 4h8m-8 4h4",
  adjust:"M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0Zm6 10a2 2 0 1 0 4 0 2 2 0 1 0-4 0Z",
  reset:"M4 4v6h6m-6 0a8.5 8.5 0 1 1 1 7",
  download:"M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
  info:"M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Zm0 8v5m0-9v.4",
  text:"M4 7V4h16v3m-8-3v16m-4 0h8", computer:"M4 5h16v12H4zM2 20h20",
  eye:"M2 12Q12-4 22 12 12 28 2 12Zm7 0a3 3 0 1 0 6 0 3 3 0 0 0-6 0",
};
const sectionIcons = ["mic","overlay","models","book","shield"];
const icon = (name,size=17) => `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
const logo = `<svg aria-hidden="true" width="28" height="28" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round"><path d="M3 16v4M9.5 10v15M16 6v13M22.5 11v13M29 14v4"/></svg>`;
const traffic = '<span class="traffic"><i></i><i></i><i></i></span>';
const esc = str => str.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const btn = (action,label,cls="",title="") => `<button class="${cls}" data-do="${action}" ${title?`title="${esc(title)}" aria-label="${esc(title)}"`:""}>${label}</button>`;
const select = (key,items,current,label) => `<label class="picker"><select aria-label="${label}" data-key="${key}">${items.map((x,i)=>`<option value="${i}" ${i===current?"selected":""}>${x}</option>`).join("")}</select>${icon("down",14)}</label>`;
const toggle = (key,value,label) => `<button type="button" role="switch" aria-checked="${value}" aria-label="${label}" class="switch" data-do="toggle:${key}"><i></i></button>`;
const group = (heading,rows) => `<div class="group"><h3>${heading}</h3><div class="rows">${rows}</div></div>`;
const row = (ico,name,control,help="") => `<div class="row">${ico?icon(ico):""}<div class="grow">${name}${help?`<small>${help}</small>`:""}</div>${control}</div>`;
function defaults() {
  return {design:0, scene:0, page:0, state:1, compare:false, live:true, placement:0, lang:0, device:0, shortcut:0, asr:0, clean:0,
    warm:true, idle:2, words:["Core ML", "Localmoco", "Parakeet", "SwiftUI", "Xcode"], blocked:["1Password","Keychain Access","Terminal","Ghostty"],
    setup:0, mic:false, access:false, test:false, ready:[0,3,5], expanded:false };
}
let s = defaults();
let held = false, timer = 0, ticker = 0, demoStart = 0;
const sums = () => Number(engines[s.asr][2])+Number(cleaners[s.clean][2]);
const shortcuts = ["⌥ Space","⌃ Space","Right ⌥"];
const keycaps = () => shortcuts[s.shortcut].split(" ").map(k=>`<kbd>${k}</kbd>`).join("");
const local = () => `<span class="local">${icon("shield",16)} On device</span>`;
const wordmark = `<div class="wordmark"><span>${logo}</span>Localmoco</div>`;
const repeat = (n,fn) => Array.from({length:n},(_,i)=>fn(i)).join("");
// Each direction has an original desktop illustration. Draw once at display size.
function wallpaper(canvas,d) {
  const w=1440,h=900;
  canvas.width=w; canvas.height=h;
  const c=canvas.getContext("2d");
  let seed=11;
  const rand=()=> (seed=seed*16807%2147483647)/2147483647;
  const gradient=(x1,y1,x2,y2,...colors)=>{
    const g=c.createLinearGradient(x1,y1,x2,y2);
    colors.forEach((color,i)=>g.addColorStop(i/(colors.length-1),color));
    return g;
  };
  c.fillStyle=[
    gradient(0,0,w,h,"#171426","#483763","#413772","#111323"),
    gradient(0,0,w,h,"#252928","#111312","#2a2d27"),
    gradient(0,0,0,h,"#452730","#ae5543","#f7a25c","#3d2233"),
    gradient(0,0,w,h,"#063f56","#116b7b","#133757","#141a30")
  ][d];
  c.fillRect(0,0,w,h);
  if(d===2){
    c.fillStyle="#ffd197";c.beginPath();c.arc(1150,315,94,0,Math.PI*2);c.fill();
    ["#b15b42","#914438","#6c3434","#4a252c","#311d24","#1c1319"].forEach((color,j)=>{
      c.fillStyle=color;c.beginPath();c.moveTo(0,h);
      let a=0;
      for(let x=0;x<=w;x+=2){
        a=a*.966+rand()*5-2.5;
        c.lineTo(x,385+j*86+80*Math.sin(.004*x+j*2)+22*Math.sin(x*.012+j*3)+a);
      }
      c.lineTo(w,h);c.fill();
    });
  } else if(d===1){
    c.rotate(.55);
    for(let x=0;x<1900;x+=96){
      c.fillStyle=gradient(x,-900,x+96,-900,"#101211","#282c29","#181b19","#0b0c0b");c.fillRect(x,-900,96,1900);
      c.fillStyle=x%672===0?"#adcf5b":"#41453f";c.fillRect(x,-900,1,1900);
    }
  } else {
    /** @type {[number,number,number,number,number,number,number,number,string,string,string][]} */
    const layers=d===0?[
      [-160,860,460,760,610,-265,1620,-65,"#bca2ff","#6044ad","#211946"],
      [-110,680,590,220,700,1000,1590,72,"#9584fd","#443084","#15122a"],
      [-120,342,460,1190,1190,80,1550,615,"#d1b5fe","#7055b8","#221944"],
      [-170,465,330,605,600,1210,1670,435,"#8776cd","#433475","#110f21"]
    ]:[
      [-180,520,620,-730,1050,860,1590,-80,"#81f8ec","#057688","#0b2347"],
      [-80,170,300,1250,975,-250,1580,550,"#71d9fd","#23559a","#101c39"],
      [-100,790,490,910,1190,-430,1580,700,"#c3ffdd","#239194","#102447"]
    ];
    for(const [x,y,x1,y1,x2,y2,x3,y3,edge,mid,end] of layers){
      c.beginPath();c.moveTo(x,y);c.bezierCurveTo(x1,y1,x2,y2,x3,y3);c.lineTo(w+300,h+300);c.lineTo(-300,h+300);c.closePath();
      c.fillStyle=gradient(0,0,w,h,mid,end,mid,end);c.fill();
      c.save();c.clip();
      for(let j=0;j<245;j++){
        const a=j/245;
        c.beginPath();c.moveTo(x,y+j);c.bezierCurveTo(x1,y1+j*(2-a),x2,y2+j*.46,x3,y3+j*1.6);
        c.globalAlpha=(1-a)**4*(.1+rand()*.34);
        c.lineWidth=2.4;c.strokeStyle=edge;c.stroke();
      }
      c.restore();
    }
  }
  const img=c.getImageData(0,0,w,h);
  for(let i=0;i<img.data.length;i+=4){
    const b=(rand()-.5)*(d===2?22:10);
    for(let j=0;j<3;j++) img.data[i+j]+=b;
  }
  c.putImageData(img,0,0);canvas.dataset.design=d;
}
function bars(n,animate=false){
  return `<span aria-hidden="true" class="bars ${animate?"moving":""}">${repeat(n,i=>{
    const a=i/n;
    const amp= Math.abs(Math.sin(10*a)**3*.67+Math.sin(21*a)*.27+Math.sin(49*a)*.1);
    return `<i style="height:${10+82*amp}%;animation-delay:-${(i*17)%49/100}s"></i>`;
  })}</span>`;
}
// Stacked phase-shifted curves for the microphone test surface.
function ribbon(){
  return `<svg aria-hidden="true" class="ribbon" viewBox="0 0 540 84" preserveAspectRatio="none">${repeat(31,i=>{
    const t=i/30;
    return `<path fill="none" stroke="currentColor" opacity="${.17+t*.35}" stroke-width=".95" d="M-5 43 C52 ${40-52*t} 84 ${90*t} 140 42 S218 ${-32+152*t} 280 42 S362 ${114-152*t} 420 42 S500 ${86*t} 550 42"/>`;
  })}</svg>`;
}

function meter(d){
  const visual = [ribbon(),bars(86,s.test),bars(75,s.test),'<span class="orb"></span>'][d];
  return `<div class="meter ${s.test?"testing":""}">
    <div class="art">${visual}</div>
    <div class="flex">${icon("mic",18)}${select("device",devices,s.device,"Microphone")}
    <div class="grow"></div>${btn("toggle:test",icon(s.test?"stop":"play",14)+(s.test?"Stop test":"Test mic"),"soft")}</div>
    ${d===1?'<div class="ticks">−60<span>−48</span><span>−36</span><span>−24</span><span>−12</span><span>0 dB</span></div>':""}
  </div>`;
}
const language = () => select("lang",languages,s.lang,"Language");
function dictation(d){
  const keys=row("keyboard","Hold to dictate",btn("keys",keycaps()+icon("down",14),"keys"));
  const lang=row("globe","Language",language());
  const overlay=row("text","Show live words",toggle("live",s.live,"Show live words"))+
    row("overlay","Position",select("placement",placements,s.placement,"Position"));
  if(d===1) return meter(d)+group("Input",keys+lang)+group("Overlay",overlay);
  if(d===2) return group("Speaking",keys+lang)+meter(d)+group("On screen",overlay);
  return meter(d)+group("Input",keys+lang)+group("Floating overlay",overlay);
}
function overlayPage(){
  return group("Placement",`<div class="placements">${placements.map((name,i)=>btn("place:"+i,`<span class="screen p${i}"><i></i></span>${name}`,s.placement===i?"chosen":"")).join("")}</div>`)+
    group("During dictation",row("text","Show live words",toggle("live",s.live,"Show live words"),"Hide for screen sharing or private conversations."))+
    `<div class="flex hint">${icon("info")}The overlay stays out of the keyboard focus.</div>`+
    btn("scene:1","Preview in Notes "+icon("right",14),"primary");
}
function modelList(models,start){
  return models.map(([name,detail,mb],i)=>{
    const active = (start?s.clean:s.asr)===i;
    const incompatible = !start && ((i===1 && s.lang!==0)||(i===0 && s.lang===3));
    const installed = s.ready.includes(start+i);
    const label = incompatible?"Change language":active?"Selected":installed?"Select":icon("download",14)+mb+" MB";
    return row("",name,btn(incompatible?"page:0":"model:"+(start+i),label,active?"selected":"soft"),incompatible?"Doesn’t support "+languages[s.lang]:detail);
  }).join("");
}
function modelPage(){
  return group("Speech recognition",modelList(engines,0))+
    group("Text cleanup",modelList(cleaners,3))+
    (s.clean===2?"":group("Memory",row("timer","Keep cleanup model warm",toggle("warm",s.warm,"Keep cleanup model warm"),"Faster responses use more memory.")+
    (s.warm?row("","Unload after",select("idle",["1 min","5 min","15 min","30 min"],s.idle,"Unload after")):"")));
}
function listPage(privacy){
  const key=privacy?"blocked":"words", items=s[key];
  const header=privacy?group("Processing", row("shield","On this device",icon("check"),"Audio, selected text and vocabulary stay here.")+
    row("","Cloud refinement",btn("cloud","Off "+icon("right",13),"soft"),"Optional for low-confidence speech.")):"";
  const hint=privacy?"These apps always stay local, even if cloud refinement is enabled.":"Add names and technical terms with the spelling and case you use.";
  return header+`<p class="intro">${hint}</p><form class="flex add" data-list="${key}"><input name="term" maxlength="42" required aria-label="${privacy?"App name":"New term"}" placeholder="${privacy?"App name":"Add a word or phrase"}"><button class="primary">${icon("plus",15)}Add</button></form>`+
    group((privacy?"Always local":"My words")+" · "+items.length,items.length?items.map((x,i)=>row(privacy?"lock":"",esc(x),btn("remove:"+i,icon("close",16),"plain","Remove "+x))).join(""):row("","No entries yet",""));
}
function contents(d){
  return [()=>dictation(d),overlayPage,modelPage,()=>listPage(false),()=>listPage(true)][s.page]();
}
function sectionNav(d){
  return `<nav>${sections.map((name,i)=>btn("page:"+i,(d===2?`<span>0${i+1}</span>`:icon(sectionIcons[i]))+name,s.page===i?"active":"")).join("")}</nav>`;
}
const searchButton=()=>btn("search",icon("search",16)+"Find a setting <kbd>⌘ K</kbd>","find");
function inspector(){
  return `<aside class="inspector"><h3>Signal path</h3>
  ${[["01","Input","16 kHz · Mono"],["02",engines[s.asr][0],"Speech recognition"],["03",cleaners[s.clean][0],"Text cleanup"],["04","Active field","Insert at cursor"]].map(([i,n,t])=>
  `<div class="node"><b>${i}</b><div>${n}<small>${t}</small></div></div>`).join("")}
  <div class="grow"></div><div class="statusline"><i></i> LOCAL ONLY</div></aside>`;
}
function settings(d){
  const title=sections[s.page];
  const panel=`<div class="pane"><div class="heading"><h1>${title}</h1>${d===2?btn("search",icon("search"),"soft","Search settings"):d===0?local():""}</div>${contents(d)}</div>`;
  if(d===1) return `<section class="window console"><div class="top">${traffic}${wordmark}<div class="grow"></div>${searchButton()}</div>${sectionNav(d)}<div class="consolebody">${panel}${inspector()}</div></section>`;
  if(d===3){
    const menu=sections.map((x,i)=>btn("page:"+i,icon(sectionIcons[i])+`<b>${x}</b><span>${[languages[s.lang],placements[s.placement],engines[s.asr][0],s.words.length+" words","On device"][i]}</span>`+icon("right",15))).join("");
    return `<section class="window palette"><div class="top">${s.expanded?btn("root",icon("back",18)+"All settings","plain"):wordmark}<div class="grow"></div>${searchButton()}</div>
      ${s.expanded?panel:`<div class="quick">${meter(d)}<nav>${menu}</nav></div><div class="top bottom">${local()}<div class="grow"></div>Hold to dictate ${btn("keys",keycaps(),"keys")}</div>`}</section>`;
  }
  return `<section class="window split"><aside class="side">${traffic}${wordmark}${d===0?searchButton():""}${sectionNav(d)}
    <div class="grow"></div>${d===2?'<div class="sunrise"><i></i></div>':""}
    ${btn(d===2?"page:4":"page:2",icon(d===0?"models":"shield",18)+`<span>${d===0?engines[s.asr][0]:"On device"}<small>${d===0?"Speech model":"Private dictation"}</small></span>`+icon("right",14),"footlink")}
    </aside>${panel}</section>`;
}

const finalPhrase=()=>phrases[s.lang]+(s.lang===3?"。":".");
const phrases=["Let’s move the review to Friday","Pasemos la revisión al viernes","Let’s move the review to Friday","把 design review 改到周五"];
function hud(d){
  const st=s.state;
  if(st===0) return "";
  const listening=st===1||st===8;
  const symbol=["","wave","timer","check","close","mic","lock","note","shield"][st];
  const messages=["","Listening","Finishing…","Inserted in Notes","Canceled","No speech detected","Microphone blocked","Couldn’t insert text","Protected app · Always local"];
  const sample=phrases[s.lang].split(" ");
  const spoken=demoStart?sample.slice(0,Math.min(sample.length,1+Math.floor((Date.now()-demoStart)/300))):sample;
  const last=spoken.pop();
  const elapsed=demoStart?Math.floor((Date.now()-demoStart)/1000):4;
  const words=st===1 && s.live?`${spoken.join(" ")} <em>${last}</em>`:messages[st];
  const action=st===6?btn("permissions","Review","soft"):st===7?btn("recover","Recover","soft"):st===5?btn("state:1","Retry","soft"):"";
  return `<div role="status" class="hud ${listening?"listening":""} ${st>4&&st<8?"warning":""}">
    ${listening&&st===1?(d===3?'<span class="orb"></span>':bars(d===1?17:11,true)):icon(symbol,18)}
    <span>${words}</span>${listening?`<time>${Math.floor(elapsed/60)}:${String(elapsed%60).padStart(2,'0')}</time>`:""}${action}
    ${btn(listening?"state:4":"state:0",icon("close",15),"dismiss",listening?"Cancel dictation":"Dismiss")}</div>`;
}
function notes(){
  if(s.state===8)return `<div class="window notes terminal"><div class="top">${traffic}<div class="grow"></div>Terminal</div><article>~/studio % <span class="caret"></span></article></div>`;
  return `<div class="notes window"><div class="top">${traffic}<div class="grow"></div>${icon("note")} Notes</div>
   <article><small>Friday, January 8 &nbsp; · &nbsp; 10:24 AM</small>
   <h2>Studio check-in</h2><p>The prototype is ready to try. I’d like to give everyone a little more time with the new shortcuts.</p>
   <p>${s.state===3?finalPhrase():""}<span class="caret"></span></p></article></div>`;
}
function menu(d){
  return `<div class="systembar"><b>${logo}</b> ${icon("adjust")} Fri 10:24 AM</div>
  <section class="window popover"><div class="flex">${wordmark}<div class="grow"></div>${local()}</div>
    ${meter(d)}
    ${row("globe","Language",language())}
    ${row("text","Live words",toggle("live",s.live,"Show live words"))}
    <hr>${btn("scene:1",icon("mic")+"Try dictation <span>"+keycaps()+"</span>","menuaction")}
    ${btn("page:0",icon("adjust")+"Settings…<span>⌘ ,</span>","menuaction")}
    ${btn("page:4",icon("shield")+"Privacy"+icon("right",14),"menuaction")}
  </section>`;
}
function setup(){
  const steps=["Set up dictation","Choose local models","Try your shortcut"];
  const n=s.setup;
  const perm=(key,label,help)=>row(key==="mic"?"mic":"keyboard",label,btn("toggle:"+key,s[key]?icon("check",14)+" Allowed":"Allow",s[key]?"selected":"soft"),help);
  const body=[
    group("Permissions",perm("mic","Microphone","Capture speech while you hold the shortcut.")+perm("access","Accessibility","Insert text into your active app.")),
    group("Language",row("globe","Speak in",language()))+group("On this Mac",row("wave",engines[s.asr][0],engines[s.asr][2]+" MB")+row("text",cleaners[s.clean][0],cleaners[s.clean][2]+" MB")),
    `<div class="practice">${btn("keys",keycaps(),"keys")}<p>Hold to speak. Release to insert.</p>
    <div class="sample">${s.state===3?finalPhrase():s.state===1?bars(24,true):"Your words will appear here"}</div>${btn("demo",icon("play",14)+"Run example","soft")}</div>`
  ][n];
  return `<section class="window welcome"><div class="flex">${wordmark}<div class="grow"></div>${local()}</div>
  <div class="steps">${repeat(3,i=>`<i class="${i<=n?"done":""}"></i>`)}</div><h1>${steps[n]}</h1>
  ${body}<div class="grow"></div>
  <div class="flex">${n?btn("step:"+(n-1),icon("back",14)+"Back","plain"):"<small>Access can be revoked in System Settings.</small>"}<div class="grow"></div>
  ${btn("next",["Continue","Download "+sums()+" MB","Finish setup"][n],"primary")}</div></section>`;
}

function frame(d){
  const content = [()=>settings(d),notes,()=>menu(d),setup][s.scene]();
  const showHud=s.scene<2;
  const placement=s.scene===1?s.placement:0;
  return `<div class="desktop ${designs[d]}"><div class="surface scene${s.scene}">${content}</div>
    ${showHud?`<div class="anchor a${placement}">${hud(d)}</div>`:""}</div>`;
}
function scale(){
  document.querySelectorAll(".tile").forEach((/** @type {HTMLElement} */ tile)=>{
    const fit=Math.min(tile.clientWidth/954,(tile.clientHeight-(s.compare?28:0))/680,1.24);
    tile.style.setProperty("--fit",String(fit));
  });
}
function render(){
  const focus=document.activeElement;
  const selector = focus instanceof HTMLElement && focus.matches(":focus-visible") && !sheet.open ? (focus.dataset.do?`[data-do="${focus.dataset.do}"]`:focus.dataset.key?`[data-key="${focus.dataset.key}"]`:""):"";
  const scroll=document.querySelector(".pane")?.scrollTop || 0;
  $("toolbar").innerHTML=`<div class="brand">${logo} Localmoco</div><div class="tabs">${designs.map((x,i)=>btn("design:"+i,`<i></i>${x}`,x+(!s.compare&&s.design===i?" active":""),x+" · "+captions[i])).join("")}</div>
  <div class="flex">${btn("compare",icon("grid",15)+"<span>Compare</span>",s.compare?"active":"",s.compare?"Return to single design":"Compare all four")}${btn("about",icon("info",17),"","Design notes and shortcuts")}</div>`;
  $("controls").innerHTML=`<div class="tabs">${scenes.map((name,i)=>btn("scene:"+i,icon(["adjust","note","tray","computer"][i],15)+name,i===s.scene?"active":"")).join("")}</div>
  <div class="flex state">${s.scene<2?select("state",states,s.state,"Dictation state")+btn("demo",icon("play",14)+"Play demo","demo"):s.scene===3?btn("step:0",icon("reset",15)+"Start over"):""}
  ${btn("reset",icon("reset",16),"","Reset study")}</div>`;
  const stage=$("stage");
  stage.className=s.compare?"compare":"";
  const list=s.compare?[0,1,2,3]:[s.design];
  if(stage.childElementCount!==list.length)stage.innerHTML=repeat(list.length,()=>'<div class="tile"><canvas aria-hidden="true"></canvas><div class="mock"></div></div>');
  list.forEach((d,i)=>{
    const tile=stage.children[i];
    const canvas=tile.querySelector("canvas");
    if(canvas.dataset.design!==String(d)) wallpaper(canvas,d);
    tile.querySelector(".mock").innerHTML=s.compare?`<div inert>${frame(d)}</div>${btn("design:"+d,designs[d]+" · "+captions[d],"expand")}`:frame(d);
  });
  scale();
  const previous=selector && document.querySelector(selector);
  if(previous instanceof HTMLElement)previous.focus({preventScroll:true});
  const pane=document.querySelector(".pane");
  if(pane)pane.scrollTop=scroll;
}
function modal(title,content){
  sheet.className=designs[s.design];
  sheet.innerHTML=`<div class="flex"><h2 class="grow">${title}</h2>${btn("close",icon("close"),"plain","Close")}</div>${content}`;
  if(!sheet.open)sheet.showModal();
  sheet.querySelector("input")?.focus();
}
const pageTerms=["language microphone shortcut key hold input device","hud pill words position cursor floating","memory unload warm cleanup speech recognition download","dictionary spelling terms","blocklist cloud on device local"];
function searchResults(query){
  const results=sections.map((name,i)=>(name+" "+pageTerms[i]).toLowerCase().includes(query.toLowerCase().trim())?btn("page:"+i,icon(sectionIcons[i])+name+icon("right",15),"menuaction"):"").join("");
  $("results").innerHTML=results||"<p>No matching settings</p>";
}
function goPage(i){
  s.page=i;s.scene=0;s.expanded=true;
  document.querySelectorAll(".pane").forEach(p=>p.scrollTop=0);
}
function changeScene(i){
  s.scene=i;s.test=false;
  if(i===0)s.expanded=s.page!==0;
  if(i===3)s.state=0;
  if(i===1&&s.state===0)s.state=1;
}
function setState(i){s.state=i;render()}
function stopDemo(){
  window.clearTimeout(timer);
  window.clearInterval(ticker);
  held=false;
  demoStart=0;
}
function startDemo(manual){
  stopDemo();
  demoStart=Date.now();
  held=manual;
  setState(1);
  ticker=window.setInterval(()=>{
    document.querySelectorAll(".anchor").forEach((node,i)=>node.innerHTML=hud(s.compare?i:s.design));
  },300);
  if(!manual)timer=window.setTimeout(finishDemo,2300);
}
function finishDemo(){
  stopDemo();
  setState(2);
  timer=window.setTimeout(()=>setState(3),360);
}
function simulateDownload(ids,callback){
  modal("Downloading models",'<progress aria-label="Download progress"></progress><p>Simulated download. No files are transferred.</p>');
  timer=window.setTimeout(()=>{
    modal("Checking files",'<progress aria-label="Verification progress"></progress><p>Checking each file against its published checksum.</p>');
    timer=window.setTimeout(()=>{s.ready.push(...ids);callback();sheet.close();render()},750);
  },950);
}
function applyLanguage(i,asr){
  s.lang=i;s.asr=asr;
  if(i===3&&s.clean===1)s.clean=0;
}
function languageChange(i){
  const required = i===3?2:i!==0&&s.asr===1?0:s.asr;
  if(required===s.asr && !(i===3&&s.clean===1)){s.lang=i;return}
  const nextCleaner=i===3&&s.clean===1?0:s.clean;
  const missing = [required,nextCleaner+3].filter(id=>!s.ready.includes(id));
  const size = missing.reduce((n,id)=>n+Number((id<3?engines[id]:cleaners[id-3])[2]),0);
  modal("Switch models?",`<p>${languages[i]} works with ${engines[required][0]} and ${cleaners[nextCleaner][0]}. Your current selection can’t handle this language mode.</p>
    <div class="flex">${btn("close","Cancel","soft")}${btn("language:"+i+":"+required,(size&&s.scene!==3?"Download "+size+" MB and switch":"Switch models"),"primary")}</div>`);
}
function act(value){
  const [action,arg,second]=value.split(":"), i=Number(arg);
  stopDemo();
  if(sheet.open)sheet.close();
  switch(action){
    case "design":s.design=i;s.compare=false;break;
    case "compare":s.compare=!s.compare;break;
    case "scene":changeScene(i);break;
    case "page":goPage(i);break;
    case "root":s.page=0;s.expanded=false;break;
    case "state":s.state=i;break;
    case "demo":startDemo(false);return;
    case "place":s.placement=i;break;
    case "toggle":s[arg]=!s[arg];break;
    case "keys":modal("Hold to dictate",shortcuts.map((k,j)=>btn("shortcut:"+j,k+(s.shortcut===j?icon("check"):""),"menuaction")).join("")+"<p>Sample shortcuts only. The preview uses Space.</p>");return;
    case "shortcut":s.shortcut=i;break;
    case "remove":(s.page===3?s.words:s.blocked).splice(i,1);break;
    case "model":{
      const choose=()=>{if(i<3)s.asr=i;else s.clean=i-3};
      if(s.lang===3&&i===4&&!second){modal("Limited language support","<p>Gemma 4 might change mixed-language phrases. Use it only if you can review the result.</p>"+btn("model:4:allow","Use Gemma 4 anyway","soft")+btn("close","Keep current model","primary"));return}
      if(!s.ready.includes(i)){simulateDownload([i],choose);return}
      choose();break;
    }
    case "language":{
      const required=Number(second);
      const ids=[required,(i===3&&s.clean===1?0:s.clean)+3].filter(id=>!s.ready.includes(id));
      if(ids.length&&s.scene!==3){simulateDownload(ids,()=>applyLanguage(i,required));return}
      applyLanguage(i,required);break;
    }
    case "cloud":modal("Cloud refinement is off","<p>A future provider could refine low-confidence speech below 78%. Before enabling it, review the provider and the exact data it receives. Protected apps always stay local.</p>"+btn("close","Keep on device","primary"));return;
    case "step":s.setup=i;s.state=0;if(!i)s.mic=s.access=false;break;
    case "next":
      if(s.setup===0&&(!s.mic||!s.access)){modal("Permission needed","<p>Allow microphone access to hear speech and Accessibility to insert words into another app. This preview only simulates permission changes.</p>"+btn("close","Review permissions","primary"));return}
      if(s.setup===1){simulateDownload([s.asr,s.clean+3],()=>s.setup=2);return}
      if(s.setup===2){s.state=0;changeScene(0);s.page=0;s.setup=0;break}
      s.setup++;break;
    case "permissions":s.mic=false;s.setup=0;changeScene(3);break;
    case "recover":modal("Text kept on this device",`<p>The original field is unavailable. Return to Notes to try again.</p><blockquote>${finalPhrase()}</blockquote><div class="flex">${btn("state:0","Discard","soft")}${btn("retry","Retry in Notes","primary")}</div>`);return;
    case "retry":s.scene=1;s.state=3;break;
    case "search":modal("Find a setting",'<input id="query" aria-label="Search settings" placeholder="Try “language” or “memory”"><div id="results"></div>');searchResults("");return;
    case "reset":s=defaults();break;
    case "about": modal("Design study",`<p>Four dark directions for Localmoco. Switch designs to compare the same task. Choose In app to check the overlay position.</p>
      ${designs.map((x,j)=>row("",x,captions[j])).join("")}<p>Press 1–4 to switch designs. Use ⌘ K to find a setting. Hold Space to dictate and release to insert. Escape cancels.</p>
      <small>Everything is simulated. No microphone, network, system permissions or clipboard access. Reset clears your changes.</small>`);return;
  }
  render();
}
document.addEventListener("click",event=>{
  const button=event.target instanceof Element && event.target.closest("button[data-do]");
  if(button instanceof HTMLButtonElement)act(button.dataset.do);
});
document.addEventListener("input",event=>{
  if(event.target instanceof HTMLInputElement&&event.target.id==="query")searchResults(event.target.value);
});
document.addEventListener("change",event=>{
  const el=event.target;
  if(!(el instanceof HTMLSelectElement))return;
  const key=el.dataset.key,i=Number(el.value);
  if(key==="state"){act("state:"+i);return}
  stopDemo();
  if(key==="lang")languageChange(i);else s[key]=i;
  render();
});
document.addEventListener("submit",event=>{
  event.preventDefault();
  const form=event.target;
  if(!(form instanceof HTMLFormElement))return;
  const input=form.querySelector("input"), term=input.value.trim(), list=s[form.dataset.list];
  if(!term||list.some(w=>w.toLowerCase()===term.toLowerCase())){
    input.setCustomValidity(term?"Already in the list":"Enter a name");input.reportValidity();input.oninput=()=>input.setCustomValidity("");return;
  }
  list.unshift(term);render();document.querySelector("form")?.querySelector("input")?.focus();
});
sheet.addEventListener("cancel",()=>window.clearTimeout(timer));
window.addEventListener("keydown",e=>{
  if(sheet.open){
    if(e.key==="Enter"&&e.target===$("query")) $("results").querySelector("button")?.click();
    return;
  }
  if(e.target instanceof HTMLInputElement||e.target instanceof HTMLSelectElement)return;
  if((e.metaKey||e.ctrlKey)&&e.key==="k"){e.preventDefault();act("search");return}
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if(e.key==="Escape"){act("state:4");return}
  if(/^[1-4]$/.test(e.key)){act("design:"+(Number(e.key)-1));return}
  if(e.code==="Space"&&!(e.target instanceof HTMLButtonElement)&& (s.scene<2||s.scene===3&&s.setup===2)){
    e.preventDefault();if(!e.repeat)startDemo(true)
  }
});
window.addEventListener("keyup",e=>{if(e.code==="Space"&&held)finishDemo()});
window.addEventListener("blur",()=>{if(held)act("state:4")});
window.addEventListener("resize",scale);
render();
