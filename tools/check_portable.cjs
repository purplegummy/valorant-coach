// Compare the offline reader with the exported Python model and sample a real POV clip.
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const {spawn}=require("node:child_process"),assert=require("node:assert/strict");
const html=fs.readFileSync("data/share/Roundview.html","utf8");
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
assert.equal(scripts.length,3);
const ctx=vm.createContext({});
vm.runInContext(scripts[0]+scripts[1]+";this.reader=makeReader(DATA);this.data=DATA;",ctx);
const queue=JSON.parse(fs.readFileSync("data/roundview-personal/playlist.json"));
assert.equal(ctx.data.rounds,queue.report.rounds);
let checked=0;
for(const clip of queue.items)for(const p of clip.points){
  assert(Math.abs(ctx.reader.predict(p.features)-p.xgboost)<1e-6);
  checked++;
}
assert(checked>0);
console.log(checked,"saved XGBoost predictions matched");
for(const d of ctx.data.examples){
  assert(d.points.length&&d.events.length&&d.video.length>10000);
  console.log(d.title,d.points.length,"estimates",d.events.length,"events");
}
const source=process.argv.includes("--clock")?"pro2":"mine2";
const input=path.join("data/roundview-personal",path.basename(queue.items.find(i=>i.source===source).src));
const decoder=spawn("ffmpeg",["-loglevel","error","-threads","2","-i",input,"-vf","fps=5,scale=1280:720","-pix_fmt","rgba","-f","rawvideo","pipe:1"]);
decoder.stderr.pipe(process.stderr);
let offset=0;
const frame=Buffer.alloc(1280*720*4),rows=[];
decoder.stdout.on("data",bytes=>{
  let i=0;
  while(i<bytes.length){
    const n=bytes.copy(frame,offset,i,i+frame.length-offset);
    i+=n;offset+=n;
    if(offset===frame.length){
      rows.push(ctx.reader.read(frame,"Omen",rows.length*200));
      offset=0;
    }
  }
});
decoder.on("close",code=>{
  assert.equal(code,0);
  const result=ctx.reader.analyze(rows,"attack",rows.length*200);
  const valid=result.points.filter(p=>p.prob!=null);
  console.log(valid.length,"estimates from",rows.length,"samples",result.events);
  assert(valid.length>0);
  if(source==="mine2"){
    assert(result.events.some(e=>e.label.includes("Paranoia")));
    const tp=result.events.find(e=>e.label.includes("Shrouded Step"));
    assert(tp);
    const atEvent=result.points.filter(p=>p.ms<=tp.ms&&tp.ms<p.until);
    assert.equal(atEvent.length,1);
    assert.equal(atEvent[0].slots["Shrouded Step"],true);
  }else assert(valid.some(p=>p.clock>=15&&p.phase==="clock"));
  assert.equal(ctx.reader.read(Buffer.alloc(frame.length),"Omen",0),null);
});
