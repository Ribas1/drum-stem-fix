const fs=require('fs'),vm=require('vm'),assert=require('assert')
function el(){return {children:[],append(a){this.children.push(a)},setAttribute(){},click(){this.onclick()},play(){return Promise.resolve()},pause(){},load(){this.currentTime=0},getContext(){return {fillRect(){},clearRect(){}}}}}
const ids={},document={getElementById:k=>ids[k]??=el(),createElement:el}
const page=fs.readFileSync(process.argv[2],'utf8')
for(const m of page.matchAll(/href="([^"]+)"/g))assert(fs.existsSync(m[1]),m[1])
const script=page.split('<script>')[1].split('</script>')[0]
new vm.Script(script)
vm.runInNewContext(script.split('})()')[0]+`
audio.onloadedmetadata()
assert(slot.join('/')==='Automatic/M14'&&mode===1&&active===1)
for(const [i,b] of $('auto').children.entries()){
 b.click();audio.onloadedmetadata()
 assert(playing&&audio.currentTime===lo&&looping===(i>0))
 if(i){
  assert(active===0)
  for(const id of ['solo','mix']){
   $(id).click();audio.onloadedmetadata()
   for(const expected of [1,0]){
    audio.currentTime=hi
    if(hi===D){audio.ended=true;audio.onended();audio.ended=false}else tick()
    assert(loading);audio.onloadedmetadata()
    assert(playing&&active===expected&&audio.currentTime===lo&&audio.src.endsWith(slot[expected]+'-'+(id==='mix'?'Mix':'Drums')+'.wav'))
   }
  }
  $('alternate').click();audio.currentTime=hi;tick();assert(audio.currentTime===lo&&active===0)
  $('alternate').click();audio.onloadedmetadata()
 }
 $('play').click();assert(!playing)
}
$('auto').children[1].click();audio.onloadedmetadata()
const point=lo+1;audio.currentTime=point
for(const k in tracks)for(const m of ['solo','mix']){
 $('sa').onchange({target:{value:k}});audio.onloadedmetadata()
 $(m).click();audio.onloadedmetadata()
 assert(audio.currentTime===point&&fs.existsSync(audio.src))
}
$('auto').children[2].click();audio.onloadedmetadata()
assert(active===0&&slot[0]===Object.keys(tracks).pop())
$('play').click()
console.log('PASS',D,$('auto').children.length-1,'sections',Object.keys(tracks))
})();`,{setTimeout(){},clearTimeout(){},document,Option:el,ResizeObserver:class{observe(){}},requestAnimationFrame(){},fs,assert,console})
