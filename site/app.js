[object Object]

// Edge glow color selector
const edgeColor=document.getElementById('edgeColor');
const edgeThemes={violet:['168,85,247','#a855f7'],white:['235,235,235','#ebebeb'],blue:['59,130,246','#3b82f6'],cyan:['34,211,238','#22d3ee'],green:['34,197,94','#22c55e'],mint:['52,211,153','#34d399'],yellow:['250,204,21','#facc15'],orange:['249,115,22','#f97316'],red:['239,68,68','#ef4444'],pink:['236,72,153','#ec4899']};
function applyEdgeTheme(name){const theme=edgeThemes[name]||edgeThemes.violet;document.documentElement.style.setProperty('--glow-rgb',theme[0]);document.documentElement.style.setProperty('--glow',theme[1]);if(edgeColor)edgeColor.value=name;}
if(edgeColor){const savedTheme=localStorage.getItem('ploto-edge-theme')||'violet';applyEdgeTheme(savedTheme);edgeColor.addEventListener('change',()=>{applyEdgeTheme(edgeColor.value);localStorage.setItem('ploto-edge-theme',edgeColor.value)});}
