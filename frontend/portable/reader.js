"use strict";
// Portable subset of positions.py, resources.py and the saved binary XGBoost model.
function makeReader(data) {
  const banks = Object.fromEntries(Object.entries(data.digits).map(([k,bank])=>
    [k,bank.map(([digit,matrix])=>[digit,matrix.flat()])]));
  function predict(fields) {
    let logit=0;
    for(const tree of data.trees) {
      let node=tree[0];
      while(node[2]!==-1) {
        const [idx,cut,left,right,missingLeft]=node;
        const value=fields[data.names[idx]];
        node=tree[(value==null ? missingLeft : Math.fround(value)<Math.fround(cut))?left:right];
      }
      logit+=node[1];
    }
    return 1/(1+Math.exp(-logit));
  }
  function read(pixels,agent,ms) {
    const offset=(x,y)=>4*(1280*y+x);
    const min=(x,y)=>{const i=offset(x,y);return Math.min(pixels[i],pixels[i+1],pixels[i+2]);};
    function fraction(x,y,w,h,match) {
      let n=0;
      for(let j=y;j<y+h;j++)for(let i=x;i<x+w;i++){
        const off=offset(i,j);
        if(match(pixels[off],pixels[off+1],pixels[off+2]))n++;
      }
      return n/(w*h);
    }
    const red=(r,g,b)=>r>135&&r-Math.max(g,b)>75;
    const white=(r,g,b)=>Math.min(r,g,b)>185&&Math.max(r,g,b)-Math.min(r,g,b)<38;
    const planted=fraction(620,16,40,11,red)>.38 && fraction(635,42,10,12,red)>.35 &&
      fraction(614,42,10,12,red)<.15 && fraction(656,42,10,12,red)<.15;
    const digits=fraction(619,23,42,17,white);
    const ticking=digits>.08&&digits<.55&&fraction(614,12,52,48,red)<.12&&
      [619,633,647].every(x=>fraction(x,23,14,17,white)>.04);
    if(!ticking&&!planted)return null;
    if(fraction(400,232,480,103,(r,g)=>g-r>22)>.42 &&
        fraction(400,390,480,100,(r,g)=>r-g>22)>.42)return null;
    function number(key) {
      const [family,cx,cy,w,h,pitch,maxCount]=data.fields[key];
      const val=(x,y)=>min(cx-w/2+x,cy-Math.floor(h/2)+y);
      const guesses=[];
      for(let count=1;count<=maxCount;count++){
        let centers=[];
        if(family==="clock"){
          if(count!==3)continue;
          if(![4,13].every(y=>fraction(631,23+y,5,4,(r,g,b)=>Math.min(r,g,b)>175)>0))continue;
          centers=[9,26,38];
        }else{
          const start=Math.floor((w-count*pitch)/2);
          let extra=0;
          for(let y=0;y<h;y++)for(let x=0;x<start;x++)extra+=(val(x,y)>205)+(val(w-1-x,y)>205);
          if(extra>h*.4)continue;
          centers=Array.from({length:count},(_,i)=>start+pitch*(i+.5));
        }
        let result="";
        for(const center of centers){
          const raw=[];
          for(let y=0;y<h;y++)for(let x=center-pitch/2;x<center+pitch/2;x++)raw.push(val(x,y));
          const sorted=raw.slice().sort((a,b)=>a-b);
          const pct=q=>{const i=(raw.length-1)*q,j=Math.floor(i);return sorted[j]+(i-j)*(sorted[j+1]-sorted[j]);};
          const lo=pct(.30),hi=pct(.95);
          if(hi<145||hi-lo<32)break;
          const cell=raw.map(v=>Math.min(1,Math.max(0,(v-lo)/(hi-lo))));
          const errors={};
          for(const [digit,ref] of banks[family]){
            let err=0;
            for(let i=0;i<cell.length;i++)err+=Math.abs(cell[i]-ref[i]);
            errors[digit]=Math.min(errors[digit]??1,err/cell.length);
          }
          const [a,b]=Object.keys(errors).sort((a,b)=>errors[a]-errors[b]);
          if(b==null||errors[a]>.145||errors[b]-errors[a]<.025)break;
          result+=a;
        }
        if(result.length===count)guesses.push(result);
      }
      if(guesses.length!==1)return null;
      const s=guesses[0];
      if(family==="clock")return Number(s[1])<=5?60*Number(s[0])+Number(s.slice(1)):null;
      return s.length>1&&s[0]==="0"?null:Number(s);
    }
    function alive(first,step) {
      let count=0;
      for(let k=0;k<5;k++){
        const x0=first+step*k-11;
        let sum=0,sq=0,lap=0;
        const a=[];
        for(let y=14;y<37;y++)for(let x=x0;x<x0+22;x++){
          const i=offset(x,y),v=Math.round(.299*pixels[i]+.587*pixels[i+1]+.114*pixels[i+2]);
          a.push(v);sum+=v;sq+=v*v;
        }
        for(let i=0;i<a.length;i++){
          const x=i%22;
          lap+=Math.abs(a[x===0?i+1:i-1]+a[x===21?i-1:i+1]+
              a[i<22?i+22:i-22]+a[i>=484?i-22:i+22]-4*a[i]);
        }
        const detail=lap/a.length,std=Math.sqrt(sq/a.length-(sum/a.length)**2);
        if(detail>19&&std>21){
          if(count!==k)return null;
          count++;
        }else if(detail>=14&&std>=15)return null;
      }
      return count||null;
    }
    function charges(xs){
      if(!xs.length)return null;
      const center=Math.round(xs.reduce((a,b)=>a+b,0)/xs.length);
      if(!fraction(center-2,702,5,3,(r,g,b)=>Math.min(r,g,b)>=180))return null;
      let n=0;
      for(const [index,x] of xs.entries()){
        let R=0,G=0,B=0,bg=0;
        const full=fraction(x-5,694,10,5,(r,g,b)=>{
          R+=r;G+=g;B+=b;return g>210&&b>130&&g-r>78&&g-b>25;
        });
        fraction(x-5,702,10,3,(r,g,b)=>{bg+=Math.max(r,g,b);return false;});
        if(G/50-bg/30<=18)return null;
        if(full>.68&&index===n)n++;
        else if(!(full<.1&&G/50>105&&(Math.max(R,G,B)-Math.min(R,G,B))/50<65))return null;
      }
      return n;
    }
    const slots=Object.fromEntries(data.agents[agent].map(s=>[s.name,charges(s.xs)]));
    const hp=number("health"),armor=number("armor"),clock=planted?null:number("clock");
    if(!(hp>0&&hp<=100)&&!Object.values(slots).some(n=>n!==null))return null;
    const left=number("left"),right=number("right");
    return {ms,agent,friends:alive(486,-44),foes:alive(794,44),phase:planted?"planted":"clock",clock,
      health:hp>0&&hp<=100?hp:null,armor:armor<=50?armor:null,slots,
      score:left!=null&&right!=null?left+"–"+right:null};
  }
  function analyze(rows,side,end) {
    const events=[],points=[],run=[],confirmed=new Map();
    let previousScore=null,lastUse=null;
    for(const row of rows){
      const prior=run.at(-1);
      if(!row||!prior||row.ms-prior.ms>450||row.agent!==prior.agent||
        (previousScore&&row.score&&row.score!==previousScore)||
        (prior.phase==="planted"&&row.phase==="clock")||
        (row.clock!=null&&prior.clock!=null&&![0,1].includes(prior.clock-row.clock))){
        run.length=0;lastUse=null;previousScore=null;confirmed.clear();
      }
      if(!row)continue;
      previousScore=row.score??previousScore;
      run.push(row);
      if(run.length>4)run.shift();
      if(run.length===4){
        const [a,b,c,d]=run;
        const changed=values=>values.every(n=>n!=null)&&values[0]===values[1]&&values[2]===values[3]&&values[1]>values[2];
        const add=label=>events.push({ms:d.ms,label,actor:row.agent});
        for(const [key,title] of [["health","Health"],["armor","Armor"],["friends","Allies alive"],["foes","Opponents alive"]]){
          if(changed(run.map(r=>r[key])))events.push({ms:d.ms,label:title+" "+b[key]+" → "+d[key],
            actor:["friends","foes"].includes(key)?"Team HUD":row.agent});
        }
        if(a.phase==="clock"&&b.phase==="clock"&&c.phase==="planted"&&d.phase==="planted")add("Spike planted");
      }
      const prev=run.at(-2);
      const slots={},groups={};
      for(const slot of data.agents[row.agent]){
        const n=prev?.slots[slot.name]===row.slots[slot.name]?row.slots[slot.name]:null;
        // Require two equal reads on each side of a drop. Allow two unreadable ticks.
        if(n!=null){
          const old=confirmed.get(slot.name);
          if(old&&old.n===n+1&&row.ms-old.ms<=800){
            events.push({ms:row.ms,label:slot.name+" · likely use",actor:row.agent});
            lastUse=row.ms;
          }
          confirmed.set(slot.name,{ms:row.ms,n});
        }
        slots[slot.name]=n==null?null:n>0;
        (groups[slot.kind]??=[]).push(n);
      }
      const p={...row,slots,side,until:Math.min(end,row.ms+200),prob:null};
      if(prev && row.friends!=null&&row.foes!=null&&row.friends===prev.friends&&row.foes===prev.foes&&
          (row.phase==="planted"||row.clock>=15&&row.clock<=100)){
        const f={attacking:Number(side==="attack"),planted:Number(row.phase==="planted"),
          alive_advantage:row.friends-row.foes,total_alive:row.friends+row.foes,clock_seconds:row.clock,
          armor:row.armor,health:row.health,recent_ability_use:lastUse!=null&&row.ms-lastUse<=5000?1:null};
        for(const [key,ns] of Object.entries(groups))if(!ns.includes(null))f["utility_"+key]=Number(ns.some(n=>n>0));
        p.prob=predict(f);
      }
      points.push(p);
    }
    return {events,points};
  }
  return {read,analyze,predict};
}
