document.addEventListener("DOMContentLoaded", () => {
 const d = window.DEFECTRA || {};
 const palette = ["#3268ed","#8057f5","#24b99a","#f2a94a","#e56b83","#2c9bb4","#6f7da8"];
 const classCanvas = document.getElementById("classChart");
 if (classCanvas && window.Chart) {
   new Chart(classCanvas,{type:"doughnut",data:{labels:Object.keys(d.classCounts||{}),datasets:[{data:Object.values(d.classCounts||{}),backgroundColor:palette,borderWidth:3,borderColor:"#fff",hoverOffset:5}]},options:{responsive:true,plugins:{legend:{position:"right",labels:{boxWidth:9,usePointStyle:true,font:{size:9,family:"Inter"}}}}}});
 }
 const metricCanvas=document.getElementById("metricChart");
 if(metricCanvas&&window.Chart){
  const names=Object.keys(d.metrics||{});
  new Chart(metricCanvas,{type:"bar",data:{labels:names,datasets:[{label:"Macro F1",data:names.map(n=>d.metrics[n].macro_f1),backgroundColor:"#8057f5",borderRadius:5},{label:"Balanced Accuracy",data:names.map(n=>d.metrics[n].balanced_accuracy),backgroundColor:"#3268ed",borderRadius:5}]},options:{responsive:true,scales:{y:{beginAtZero:true,max:1,ticks:{font:{size:9}}},x:{ticks:{font:{size:9}}}},plugins:{legend:{labels:{font:{size:9},boxWidth:9}}}}});
 }
 const evalCanvas=document.getElementById("evalChart");
 if(evalCanvas&&window.Chart){
  const names=Object.keys(d.metrics||{});
  new Chart(evalCanvas,{type:"bar",data:{labels:names,datasets:[{label:"Macro F1",data:names.map(n=>d.metrics[n].macro_f1),backgroundColor:"#8057f5",borderRadius:5},{label:"Balanced Accuracy",data:names.map(n=>d.metrics[n].balanced_accuracy),backgroundColor:"#3268ed",borderRadius:5}]},options:{responsive:true,scales:{y:{beginAtZero:true,max:1}},plugins:{legend:{labels:{font:{size:9},boxWidth:9}}}}});
 }
 const matrixWrap=document.getElementById("matrixWrap");
 if(matrixWrap&&d.confusion){
  const labels=d.confusion.labels, matrix=d.confusion.matrix;
  let html='<table class="matrix"><thead><tr><th>Aktual ↓ / Prediksi →</th>'+labels.map(x=>'<th>'+escapeText(x)+'</th>').join('')+'</tr></thead><tbody>';
  matrix.forEach((row,i)=>{html+='<tr><th>'+escapeText(labels[i])+'</th>';row.forEach((v,j)=>{html+='<td class="'+(i===j?'diag':v===0?'zero':'')+'">'+v+'</td>'});html+='</tr>'});
  matrixWrap.innerHTML=html+'</tbody></table>';
 }
 const fileInput=document.querySelector('.dropzone input');
 if(fileInput){fileInput.addEventListener('change',()=>{const f=fileInput.files[0];const label=fileInput.closest('.dropzone').querySelector('b');if(f)label.textContent=f.name;});}
});
function escapeText(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
