"use strict";
const $ = id => document.getElementById(id);
const video = $("replay");
const scrub = $("scrub");
const pct = p => Math.round(p*100) + "%";
const time = s => (s>=3600? Math.floor(s/3600)+":":"")+[Math.floor(s/60)%60,Math.floor(s%60)].map(n=>String(n).padStart(2,"0")).join(":");
let items = [], index = 0, duration = 0, pointList = [];
const put=(id,value)=>{$(id).textContent=value};
function draw(){
  const x = t => 1000*t/duration;
  let markup = [4,54,104].map(y=>'<path stroke="#373c42" stroke-width="1" d="M0 '+y+'H1000"/>').join("");
  for(const s of pointList){
    if(s.attack_win==null)continue;
    const y = 104-100*s.attack_win;
    const prev = pointList[pointList.indexOf(s)-1];
    if(prev?.attack_win!=null && s.time-prev.time<=1.05){
      markup+='<path stroke="#c2f76b" stroke-width="2" d="M'+x(s.time)+' '+(104-100*prev.attack_win)+' V'+y+'"/>';
    }
    const end = x(Math.min(duration,s.time+1));
    markup+='<path stroke="none" fill="#c2f76b12" d="M'+x(s.time)+' 104 V'+y+' H'+end+' V104Z"/>';
    markup+='<path stroke="#c2f76b" stroke-width="3" d="M'+x(s.time)+' '+y+'H'+end+'"/>';
  }
  $("chart").innerHTML=markup+'<path id="cursor" d="M0 0V108" stroke="#fff"/>';
  $("ticks").replaceChildren(...[0,.25,.5,.75,1].map(f=>{const e=document.createElement("span");e.textContent=time(duration*f);return e;}));
}
function render(){
  if(!pointList.length)return;
  const t = Math.min(video.currentTime,duration-.001);
  const s = pointList.find(p=>p.time<=t && t<p.time+1);
  const p=s?.attack_win;
  scrub.value=t;
  put("time",time(t)+" / "+time(duration));
  $("cursor").setAttribute("transform","translate("+1000*t/duration+",0)");
  put("chance",p==null?"—":pct(p));
  $("fill").style.width=p==null?"0":pct(p);
  $("fill").parentElement.classList.toggle("unknown",p==null);
  put("attack","Attack "+(p==null?"—":pct(p)));
  put("defense","Defense "+(p==null?"—":(100-Math.round(p*100))+"%"));
  put("alive",s?s.attackers+" vs "+s.defenders:"—");
  put("phase",!s?"—":s.phase==="planted"?"Planted":time(s.clock));
  put("support",s?.rounds??"—");
  put("status",!s?"Waiting for a stable first-person HUD.":p==null?"No supporting rounds for this state.":s.attack_wins+" attack wins in "+s.rounds+" comparable rounds. "+(s.rounds<10?"Small sample.":"Estimate includes smoothing."));
}
function select(i){
  index=(i+items.length)%items.length;
  const item=items[index];
  $("round").value=index;
  put("event",item.tournament+" · "+item.source+" · "+time(item.start/1000));
  put("title",item.map+" · Round "+item.number);
  put("training","Held-out replay · Estimate based on "+item.training+" rounds excluding this "+item.holdout+".");
  pointList=item.points;
  duration=pointList.at(-1).time+1;
  scrub.max=duration;
  video.src=item.src;
  draw();render();
  video.play().catch(()=>{});
}
$("back").onclick=()=>select(index-1);
$("forward").onclick=()=>select(index+1);
$("round").onchange=e=>select(Number(e.target.value));
scrub.oninput=()=>{video.currentTime=Number(scrub.value);render();};
for(const name of ["timeupdate","loadedmetadata","seeked"]) video.addEventListener(name,render);
video.onerror=()=>put("status","Could not decode this local video.");
document.addEventListener("keydown",e=>{
 if(e.target.matches("input,select,button,video")||!items.length)return;
 if(e.key==="ArrowRight")select(index+1);
 if(e.key==="ArrowLeft")select(index-1);
 if(e.code==="Space"){e.preventDefault();if(video.paused)video.play();else video.pause();}
});
fetch("/playlist.json",{cache:"no-store"}).then(r=>r.json()).then(data=>{
 items=data.items;
 if(!items.length||items.some(i=>!/^\/media\/round-\d+\.mp4$/.test(i.src)))throw Error("No valid local clips.");
 items.forEach((item,i)=>$("round").add(new Option(item.map+" · R"+item.number,i)));
 $("notice").hidden=true;$("board").hidden=false;select(0);
}).catch(e=>put("notice",e.message));
