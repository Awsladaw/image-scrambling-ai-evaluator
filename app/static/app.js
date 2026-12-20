const $=id=>document.getElementById(id);
let state=null,config=null,datasets=[],models=[],experiments=[],parameterSets=[],previewIndex=0;
let connected=false,submitting=false,uploadController=null,clientError='',lastJob=null,polling=false,metricRequest=0;
let qwenDatasets=[],qwenDatasetError='',inferenceResultRequest=0;
let qwenKeyBusy=false,qwenKeyError='';
const kindNames={import:'数据导入',scramble:'数据集生成',evaluate:'训练 / 识别',import_model:'模型导入',select:'数据切换'};
async function api(path,options={}){const response=await fetch('/api'+path,options);if(!response.ok){let message;try{const body=await response.json();message=typeof body.detail==='string'?body.detail:JSON.stringify(body.detail);}catch{message=response.statusText;}throw Error(message||response.statusText);}return response.json();}
function optionList(id,items,preferred=[],multiple=false){const select=$(id),old=preferred.length?preferred:[...select.selectedOptions].map(o=>o.value);select.replaceChildren();for(const [value,text] of items){const o=new Option(text,value);o.selected=old.includes(value);select.add(o);}if(!multiple&&!select.value&&select.options.length)select.selectedIndex=0;}
function datasetName(d){return `${d.kind==='scrambled'?'置乱':'原图'} · ${d.name} · ${d.id.slice(-8)}`;}
function testDatasetOptions(items){
    const labels=items.map(d=>{
        const name=d.name.split(' / ').at(-1).replace(/Arnold 整数映射 · iterations=(\d+)/,'Arnold $1 次');
        const total=Object.values(d.counts.test||{}).reduce((sum,n)=>sum+n,0);
        return `${name} · ${total.toLocaleString('zh-CN')} 张`;
    });
    return items.map((d,i)=>[d.id,labels.indexOf(labels[i])===labels.lastIndexOf(labels[i])
        ?labels[i]:`${labels[i]} · ${d.id.slice(-8)}`]);
}
function inferenceModelName(model){
    const name=model.name.replace(/^本机批次 · /,'').replace(/ResNet(18|50)/,'ResNet-$1');
    if(!model.name.startsWith('本机批次 · '))return name;
    const transform=model.trained_transform;
    const condition=transform?.algorithm==='arnold'
        ?`Arnold ${transform.parameters.iterations} 次`
        :({logistic:'Logistic',lorenz:'Lorenz',cellular:'元胞自动机'}[transform?.algorithm]||'原图');
    return `${name.split(' · ')[0]} · ${condition} · ${name.split(' · ').at(-1)}`;
}
function chosen(id){return datasets.find(d=>d.id===$(id).value);}
function selectedTrain(){return [...$('train-datasets').selectedOptions].map(o=>o.value);}
function number(id){return Number($(id).value);}
function device(){return $('runtime-device').value;}
function counts(d){return Object.entries(d?.counts||{}).map(([k,v])=>`${{train:'训练',val:'验证',test:'测试'}[k]||k} ${Object.values(v).reduce((a,b)=>a+b,0)} 张`).join(' / ');}
function recipeText(recipe){return recipe?`${config?.algorithm_schemas[recipe.algorithm]?.name||recipe.algorithm} · ${JSON.stringify(recipe.parameters)}`:'原图';}
function lockControls(){const busy=!connected||submitting||state?.busy;document.querySelectorAll('[data-mutates]').forEach(el=>el.disabled=busy);
$('btn-scramble').disabled=busy||!$('source-dataset').value;$('btn-preview').disabled=$('btn-scramble').disabled;$('btn-next-preview').disabled=$('btn-preview').disabled;
$('btn-train').disabled=busy||!selectedTrain().length;$('btn-evaluate').disabled=busy||!$('saved-model').value||!$('evaluation-dataset').value;
const qwen=$('inference-mode').value==='qwen';
$('btn-predict').disabled=busy||!$('predict-file').files.length||(qwen?!config?.qwen_vision?.configured:!$('saved-model').value);
$('btn-qwen-batch').disabled=busy||!config?.qwen_vision?.configured||!$('qwen-dataset').value;
$('btn-qwen-resume').disabled=$('btn-qwen-batch').disabled;
$('qwen-api-key').disabled=busy||qwenKeyBusy;
$('btn-qwen-connect').disabled=busy||qwenKeyBusy||!$('qwen-api-key').value.trim();
$('btn-qwen-disconnect').disabled=busy||qwenKeyBusy;
$('btn-stop-task').disabled=!connected||state?.active_job?.status==='stopping'||!(state?.active_job?.can_stop||uploadController);}
function showState(){lockControls();if(!state){$('connection').textContent='连接中断';$('task-notice').textContent=clientError;return;}const runtime=state.runtime;
$('connection').textContent = connected ? (state.busy ? '任务运行中' : '服务在线') : '连接中断';
$('connection').classList.toggle('offline', !connected);
$('hardware').textContent = runtime?.cuda_available ? runtime.gpu_names.join(' / ').replace('NVIDIA GeForce ', '') : 'CPU';
$('runtime-info').textContent=device()==='cpu'?'使用 CPU':runtime?.cuda_available?`可用 GPU：${runtime.gpu_names.join(' / ')}`:'CUDA 未启用，自动模式使用 CPU；可用 start_gpu.cmd 启动 GPU 环境';
const job=state.active_job||state.latest_job;let text='就绪';
if(clientError)text=clientError;else if(state.active_job)text=`${kindNames[job.kind]||job.kind} · ${job.progress.toFixed(1)}% · ${job.message}`;else if(job?.status==='error')text='上次任务失败：'+job.error;
else if(job?.status==='cancelled')text=job.cleanup_complete?'已停止，本次任务新输出已清理。':`已停止：${job.message}`;else if(job?.status==='done')text=job.message||'上次任务已完成';if(submitting&&!state.active_job)text='正在提交 / 上传…';
const notice=$('task-notice');
notice.textContent=text;
const dialog = document.querySelector('dialog[open]');
if (dialog) dialog.querySelector('.dialog-error').textContent = clientError;
$('btn-stop-task').hidden = !state.active_job && !uploadController;

notice.classList.toggle('error',Boolean(clientError||job?.status==='error'));
notice.classList.toggle('quiet',!clientError&&!state.active_job&&!submitting&&(!job||job.status==='done'));
$('btn-stop-task').textContent=job?.status==='stopping'?'正在停止…':'停止';}
function datasetDetails(){const source=chosen('source-dataset'),d=chosen('dataset-export');$('source-info').textContent=source?`${counts(source)} · ${source.image_size||224}×${source.image_size||224}`:'请先导入原始数据';$('dataset-export-info').textContent=d?`${counts(d)} · ${recipeText(d.transform)}`:'';
$('download-dataset').hidden=!d;if(d)$('download-dataset').href='/api/datasets/'+encodeURIComponent(d.id)+'/download';const selected=datasets.filter(d=>selectedTrain().includes(d.id));$('train-data-info').textContent=selected.map(d=>`${d.name}：${counts(d)}${!d.counts.val?'（缺少验证集，不能正式训练）':''}`).join('；');
lockControls();}
function modelDetails(){const m=models.find(m=>m.id===$('saved-model').value);$('saved-model-info').textContent=m?`${m.arch} · 输入 ${m.image_size}×${m.image_size} · 训练输入：${m.trained_transform?recipeText(m.trained_transform):m.trained_iterations?'Arnold '+m.trained_iterations+' 次':'原图'} · ${m.dataset_id?'来源：'+m.dataset_name:'外部模型，训练样本重合检查可能不完整'}`:'';$('download-model').hidden=!m;if(m)$('download-model').href='/api/models/'+encodeURIComponent(m.id)+'/download';lockControls();}
function algorithmFields(){const schema=config.algorithm_schemas[$('algo').value];$('algo-description').textContent=schema.description;$('algorithm-parameters').replaceChildren();for(const [key,spec] of Object.entries(schema.fields)){const label=document.createElement('label');label.textContent=spec.label;const input=document.createElement('input');input.id='param-'+key;input.type='number';input.value=spec.default;input.min=spec.min;input.max=spec.max;input.step=spec.step;input.dataset.mutates='';label.append(input);$('algorithm-parameters').append(label);}parameterSets=[];renderParameters();$('preview-images').hidden=true;lockControls();}
function currentParameters(){const result={};for(const [key,spec] of Object.entries(config.algorithm_schemas[$('algo').value].fields)){const value=Number($('param-'+key).value);if(!Number.isFinite(value)||value<spec.min||value>spec.max||spec.integer&&!Number.isInteger(value))throw Error('请检查算法参数：'+spec.label);result[key]=value;}return result;}
function renderParameters(){$('parameter-list').replaceChildren();parameterSets.forEach((p,i)=>{const li=document.createElement('li');li.textContent=Object.entries(p).map(([k,v])=>`${k}=${v}`).join('，')+' ';const button=document.createElement('button');button.className='btn compact';button.dataset.mutates='';button.textContent='移除';button.onclick=()=>{parameterSets.splice(i,1);renderParameters();lockControls();};li.append(button);$('parameter-list').append(li);});lockControls();}
async function preview(){try{clientError='';const result=await api('/scramble/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source_dataset_id:$('source-dataset').value,algorithm:$('algo').value,parameters:currentParameters(),sample_index:previewIndex})});$('preview-original').src=result.original;$('preview-scrambled').src=result.scrambled;$('preview-images').hidden=false;$('preview-info').textContent=`${result.file} · ${result.label} ${result.transform.warnings.join('；')}`;showState();}catch(e){error(e);}}
async function refreshLists(prefer={}){const previousEvaluation=$('evaluation-dataset').value;const [catalog,list,history]=await Promise.all([api('/datasets'),api('/models'),api('/experiments')]);datasets=catalog.datasets.filter(d=>d.status==='ready');models=list.models;experiments=history.experiments;
optionList('source-dataset',datasets.filter(d=>d.kind!=='scrambled').map(d=>[d.id,datasetName(d)]),!$('source-dataset').value&&catalog.active_dataset?[catalog.active_dataset]:[]);optionList('dataset-export',datasets.map(d=>[d.id,datasetName(d)]),prefer.dataset ? [prefer.dataset] : [$('dataset-export').value || $('source-dataset').value]);
optionList('train-datasets',datasets.map(d=>[d.id,datasetName(d)]),prefer.train||[],true);if(!selectedTrain().length&&datasets.length)$('train-datasets').value=(datasets.find(d=>d.counts.val)||datasets[0]).id;
optionList('evaluation-dataset',testDatasetOptions(datasets),prefer.dataset?[prefer.dataset]:[]);optionList('saved-model',models.map(m=>[m.id,inferenceModelName(m)]),prefer.model?[prefer.model]:[]);optionList('train-initial-model',models.map(m=>[m.id,m.name]));if(!previousEvaluation&&!prefer.dataset){const initial=models.find(m=>m.id===$('saved-model').value);if(datasets.some(d=>d.id===initial?.dataset_id))$('evaluation-dataset').value=initial.dataset_id;}
optionList('experiment-select',experiments.map(e=>[e.id,`${{done:'已完成',cancelled:'已停止',error:'失败',running:'运行中'}[e.status]||e.status} · ${e.parameters.arch||'旧版'} · ${e.dataset_name} · ${e.id.slice(-8)}`]),prefer.experiment?[prefer.experiment]:[]);
if (prefer.dataset) {
    $('dataset-search').value = '';
    for (const button of $('filters').children) button.setAttribute('aria-pressed', button.dataset.kind === 'all');
}
renderLibrary();
modelDetails();if($('inference-mode').value==='qwen-batch')await refreshQwenDatasets();else await refreshInferenceResult();}
function showPrediction(result){
    const qwen=result.provider==='qwen';
    const panel=$('prediction-result'), mode=qwen?'qwen':'single';
    const label={cat:'猫',dog:'狗',unknown:'无法判断'}[result.prediction]||result.prediction;
    const details=qwen
        ? '千问视觉 · '+result.model_name
        : result.device_name+' · '+(result.transform_applied?'已按模型配置置乱一次':'直接读取输入');
    panel.dataset.mode=mode;
    panel.hidden=$('inference-mode').value!==mode;
    $('prediction-label').textContent=`预测：${label} · ${details}`;
    $('prediction-image').src=result.processed_image;
    const table=$('prediction-table');
    table.replaceChildren();
    table.hidden=qwen;
    for(const [name,p] of Object.entries(result.probabilities||{})){
        const row=document.createElement('tr');
        for(const value of [name,percent(p)])row.append(tableCell(value));
        table.append(row);
    }
}
async function refreshState(){if(polling)return;polling=true;try{state=await api('/status');if(!connected)clientError='';connected=true;const settings=state.qwen_vision;if(config&&settings&&!qwenKeyBusy){const previous=config.qwen_vision;if(!previous||Object.keys(settings).some(name=>settings[name]!==previous[name])){config.qwen_vision=settings;renderQwenConnection();qwenBatchDetails();}}const job=state.latest_job;const newTerminal=job&&['done','cancelled','error'].includes(job.status)&&job.id!==lastJob;if(newTerminal){lastJob=job.id;const result=job.result||{},prefer={};if(job.status==='done'){if(result.datasets?.length){prefer.dataset=result.datasets[0].id;prefer.train=[prefer.dataset];}if(result.experiment_id)prefer.experiment=result.experiment_id;if(result.model_id)prefer.model=result.model_id;if(result.model_count){const row=result.summary.at(-1);prefer.dataset=row.dataset_id;prefer.model='bundle:trained_classifier:'+row.experiment_id;}if(result.probabilities||result.provider==='qwen')showPrediction(result);}await refreshLists(prefer);await refreshMetrics();}}catch(e){connected=false;clientError='连接服务失败：'+e.message;}finally{polling=false;showState();}}
async function submit(path,options){if(submitting||state?.busy)return;submitting=true;clientError='';lockControls();try{await api(path,options);document.querySelector('dialog[open]')?.close();}catch(e){if(e.name!=='AbortError')clientError=e.message;}finally{submitting=false;uploadController=null;await refreshState();showState();}}
function post(path,body){return submit(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});}
function error(e){clientError=e.message;showState();}
function upload(path,file){if(!file){error(Error('请先选择文件'));return;}uploadController=new AbortController();return submit(path,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file,signal:uploadController.signal});}
$('btn-import').onclick=()=>{const query=new URLSearchParams({filename:$('import-file').files[0]?.name||'dataset.zip',validation_ratio:$('validation-ratio').value});if($('max-per-class').value)query.set('max_per_class',$('max-per-class').value);upload('/dataset/upload?'+query,$('import-file').files[0]);};
$('btn-import-model').onclick=()=>upload('/models/import?filename='+encodeURIComponent($('model-file').files[0]?.name||'model.zip'),$('model-file').files[0]);
$('btn-stop-task').onclick=async()=>{const seen=state?.active_job?.id,controller=uploadController;try{await refreshState();const active=state?.active_job;if(active&&(!seen||seen===active.id)&&active.can_stop)await api('/jobs/'+active.id+'/stop',{method:'POST'});controller?.abort();await refreshState();}catch(e){error(e);}};
$('algo').onchange=algorithmFields;$('btn-preview').onclick=preview;$('btn-next-preview').onclick=()=>{previewIndex++;preview();};
$('btn-add-parameter').onclick=()=>{try{if(parameterSets.length>=24)throw Error('最多添加 24 组参数');const p=currentParameters();if(!parameterSets.some(v=>JSON.stringify(v)===JSON.stringify(p)))parameterSets.push(p);renderParameters();}catch(e){error(e);}};
$('btn-presets').onclick=()=>{parameterSets=structuredClone(config.algorithm_schemas[$('algo').value].presets);renderParameters();};$('btn-clear-parameters').onclick=()=>{parameterSets=[];renderParameters();};
$('btn-scramble').onclick=()=>{try{post('/scramble',{source_dataset_id:$('source-dataset').value,algorithm:$('algo').value,parameter_sets:parameterSets.length?parameterSets:[currentParameters()]});}catch(e){error(e);}};
$('btn-train').onclick=()=>post('/train',{dataset_ids:selectedTrain(),arch:$('arch').value,epochs:number('epochs'),batch_size:number('batch-size'),lr:number('lr'),image_size:number('image-size'),optimizer:$('optimizer').value,weight_decay:number('weight-decay'),early_stopping:number('early-stopping'),seed:number('seed'),device:device(),pretrained:$('initialization').value==='imagenet',initial_model_id:$('initialization').value==='saved'?$('train-initial-model').value:null,include_original:$('include-original').checked});
$('initialization').onchange=()=>{$('initial-model-area').hidden=$('initialization').value!=='saved';if($('initialization').value==='saved')$('train-initial-model').onchange();};$('train-initial-model').onchange=()=>{const m=models.find(m=>m.id===$('train-initial-model').value);if(m){$('arch').value=m.arch;$('image-size').value=m.image_size;}};
$('train-datasets').onchange=()=>{const chosen=datasets.filter(d=>selectedTrain().includes(d.id));if(chosen.length===1)$('image-size').value=chosen[0].image_size||224;datasetDetails();};for(const id of ['source-dataset','dataset-export'])$(id).onchange=datasetDetails;
$('evaluation-dataset').onchange=refreshInferenceResult;
$('input-preparation').onchange=refreshInferenceResult;
$('saved-model').onchange=()=>{modelDetails();refreshInferenceResult();};
$('runtime-device').onchange=showState;
function updateInferenceMode(){
    const mode=$('inference-mode').value, qwen=mode==='qwen', qwenBatch=mode==='qwen-batch';
    $('local-model-options').hidden=qwen||qwenBatch;
    $('qwen-connection').hidden=!qwen&&!qwenBatch;
    if((qwen||qwenBatch)&&!config?.qwen_vision?.configured)$('qwen-connection').open=true;
    $('batch-options').hidden=mode!=='dataset';
    $('single-options').hidden=mode!=='single'&&!qwen;
    $('qwen-options').hidden=!qwen;
    $('qwen-batch-options').hidden=!qwenBatch;
    $('inference-settings').hidden=qwen||qwenBatch;
    $('evaluation-batch-field').hidden=mode!=='dataset';
    $('btn-evaluate').hidden=mode!=='dataset';
    $('btn-predict').hidden=mode!=='single'&&!qwen;
    $('btn-qwen-batch').hidden=!qwenBatch;
    if(!qwenBatch)$('btn-qwen-resume').hidden=true;
    renderQwenConnection();
    $('prediction-result').hidden=$('prediction-result').dataset.mode!==mode;
    lockControls();
    refreshInferenceResult();
    if(qwenBatch)refreshQwenDatasets();
}

function renderQwenConnection(){
    const settings=config?.qwen_vision;
    $('btn-qwen-disconnect').hidden=!settings?.session_key;
    $('qwen-key-status').textContent=qwenKeyError
        ||(qwenKeyBusy?'正在连接…':settings?.configured?`百炼 · ${settings.model}`:'接入百炼');
}

async function updateQwenKey(value){
    if(!config||qwenKeyBusy)return;
    qwenKeyBusy=true;
    qwenKeyError='';
    $('qwen-api-key').value='';
    renderQwenConnection();
    lockControls();
    try{
        config.qwen_vision=await api('/qwen/credentials',{
            method:'PUT',
            headers:{'Content-Type':'application/json'},
            body:JSON.stringify({api_key:value}),
        });
        $('qwen-connection').open=!config.qwen_vision.configured;
    }catch(e){
        qwenKeyError=e.message==='Not Found'?'请重新启动新版项目后配置。':e.message;
    }finally{
        qwenKeyBusy=false;
        renderQwenConnection();
        qwenBatchDetails();
    }
}

function qwenSampleSize(){
    return $('qwen-sample-size').value==='all'?null:number('qwen-sample-size');
}
function qwenRunForSelection(statuses){
    return experiments.find(e=>e.parameters.training_mode==='qwen_dataset_evaluation'
        &&statuses.includes(e.status)&&e.dataset_id===$('qwen-dataset').value
        &&e.parameters.per_class===qwenSampleSize());
}
function qwenBatchDetails(){
    const dataset=qwenDatasets.find(item=>item.id===$('qwen-dataset').value);
    const status=$('qwen-batch-info');
    const previous=qwenRunForSelection(['cancelled','error']);
    $('btn-qwen-resume').hidden=!previous||$('inference-mode').value!=='qwen-batch';
    if(dataset){
        const {cat,dog}=dataset.counts.test;
        const perClass=qwenSampleSize();
        const [cats,dogs]=perClass===null?[cat,dog]:Array(2).fill(Math.min(perClass,cat,dog));
        status.textContent=`本次调用百炼 ${(cats+dogs).toLocaleString('zh-CN')} 次，可能产生费用`;
        if(previous?.processed)status.textContent+=` · 上次已完成 ${previous.processed} 张`;
    }else{
        status.textContent=qwenDatasetError||'请先导入带猫狗测试集的数据集。';
    }
    lockControls();
    if($('inference-mode').value==='qwen-batch')refreshInferenceResult();
}
async function refreshQwenDatasets(){
    try{
        qwenDatasets=(await api('/evaluate/qwen/datasets')).datasets;
        qwenDatasetError='';
    }catch(e){
        qwenDatasets=[];
        qwenDatasetError=e.message==='Not Found'?'需要重启项目以加载千问批量评估。':e.message;
    }
    optionList('qwen-dataset',testDatasetOptions(qwenDatasets));
    qwenBatchDetails();
}
$('inference-mode').onchange=updateInferenceMode;
$('predict-file').onchange=lockControls;
$('qwen-api-key').oninput=lockControls;
$('qwen-credentials-form').onsubmit=event=>{
    event.preventDefault();
    const value=$('qwen-api-key').value.trim();
    if(value)updateQwenKey(value);
};
$('btn-qwen-disconnect').onclick=()=>updateQwenKey(null);
$('qwen-dataset').onchange=qwenBatchDetails;
$('qwen-sample-size').onchange=qwenBatchDetails;
function startQwenEvaluation(resume){
    return post('/evaluate/qwen',{
        dataset_id:$('qwen-dataset').value,
        per_class:qwenSampleSize(),
        resume_experiment_id:resume?qwenRunForSelection(['cancelled','error'])?.id:null,
    });
}
$('btn-qwen-batch').onclick=()=>startQwenEvaluation(false);
$('btn-qwen-resume').onclick=()=>startQwenEvaluation(true);
$('btn-evaluate').onclick=()=>post('/evaluate/saved',{model_id:$('saved-model').value,dataset_id:$('evaluation-dataset').value,conditions:'dataset',input_mode:$('input-preparation').value,iterations:[],batch_size:number('evaluation-batch-size'),device:device()});
$('btn-predict').onclick=()=>{
    const file=$('predict-file').files[0];
    delete $('prediction-result').dataset.mode;
    $('prediction-result').hidden=true;
    if($('inference-mode').value==='qwen')return upload('/predict/qwen',file);
    const query=new URLSearchParams({model_id:$('saved-model').value,input_mode:$('input-preparation').value,device:device()});
    return upload('/predict?'+query,file);
};
function percent(v){return v==null?'—':(v*100).toFixed(2)+'%';}function tableCell(text,header=false){const td=document.createElement(header?'th':'td');td.textContent=text;return td;}
function matrixTable(row){
    const table=document.createElement('table'),head=document.createElement('tr');
    head.append(tableCell('真实 / 预测',true));
    for(const name of row.prediction_classes||row.classes)head.append(tableCell(name,true));
    table.append(head);
    row.confusion_matrix.forEach((values,index)=>{
        const line=document.createElement('tr');
        line.append(tableCell(row.classes[index],true));
        for(const value of values)line.append(tableCell(value));
        table.append(line);
    });
    return table;
}

function selectedInferenceExperiment(){
    const mode=$('inference-mode').value;
    if(mode==='qwen-batch')return qwenRunForSelection(['done']);
    if(mode!=='dataset')return null;
    const model=models.find(item=>item.id===$('saved-model').value);
    const dataset=$('evaluation-dataset').value,input=$('input-preparation').value;
    if(!model||!dataset)return null;
    const matching=experiments.filter(item=>item.status==='done'&&item.dataset_id===dataset);
    return matching.find(item=>item.parameters.training_mode==='saved_model_evaluation'
        &&item.parameters.model_id===model.id&&item.parameters.conditions==='dataset'
        &&(item.parameters.input_mode||'prepared')===input)
        ||(input==='prepared'&&dataset===model.dataset_id
            ?matching.find(item=>item.id===model.experiment_id):null);
}

async function refreshInferenceResult(){
    const request=++inferenceResultRequest;
    const panel=$('inference-result');
    const experiment=selectedInferenceExperiment();
    panel.hidden=true;
    if(!experiment)return;
    try{
        const {rows}=await api('/metrics?experiment_id='+encodeURIComponent(experiment.id));
        if(request!==inferenceResultRequest||rows.length!==1||rows[0].test_acc==null)return;
        const [row]=rows;
        $('inference-accuracy').textContent=percent(row.test_acc);
        $('inference-f1').textContent=percent(row.f1);
        const items=row.confusion_matrix?[matrixTable(row)]:[];
        $('inference-matrix').replaceChildren(...items);
        $('inference-confusion').hidden=!row.confusion_matrix;
        $('inference-result-link').onclick=()=>{
            $('experiment-select').value=experiment.id;
            refreshMetrics();
        };
        const downloadable=['saved_model_evaluation','qwen_dataset_evaluation']
            .includes(experiment.parameters.training_mode);
        const link=$('inference-export');
        if(downloadable){
            link.href='/api/evaluations/'+encodeURIComponent(experiment.id)+'/download/predictions';
            link.removeAttribute('download');
        }else{
            const summary={experiment_id:experiment.id,dataset:experiment.dataset_name,metrics:row};
            link.href='data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(summary,null,2));
            link.download=experiment.id+'_metrics.json';
        }
        link.hidden=false;
        panel.hidden=false;
    }catch{
        // The full experiment history remains available if the compact preview cannot load.
    }
}

async function refreshMetrics(){const request=++metricRequest,id=$('experiment-select').value;if(!id){$('metrics-table').querySelector('tbody').replaceChildren();$('chart').replaceChildren();$('confusion-matrices').replaceChildren();return;}try{const result=await api('/metrics?experiment_id='+encodeURIComponent(id));if(request!==metricRequest)return;const e=result.experiment,p=e.parameters||{};
$('experiment-info').textContent=`${e.dataset_name} · ${e.id} · ${p.arch||''} · ${p.device_name||p.device||'历史设备未记录'} · ${e.status}${p.training_mode==='prepared_dataset_training'?' · 读取保存数据训练，未重复置乱':''}${p.model_name?' · 模型：'+p.model_name:''}${p.training_mode==='saved_model_evaluation'?' · 测试处理：'+(p.applied_transform?recipeText(p.applied_transform):'直接读取已选数据'):''}`;
if(p.training_mode==='qwen_dataset_evaluation'){
    const row=result.rows[0];
    $('experiment-info').textContent+=` · ${p.per_class===null?'全量测试集':'均衡抽样'} · 未获有效标签 ${row?.invalid_predictions??'—'} 张`;
    if(row?.rejected_requests)$('experiment-info').textContent+=`（请求被拒绝 ${row.rejected_requests} 张）`;
}
const body=$('metrics-table').querySelector('tbody');body.replaceChildren();$('confusion-matrices').replaceChildren();for(const row of result.rows){const tr=document.createElement('tr');for(const value of [row.display_label||row.label,percent(row.test_acc),percent(row.precision),percent(row.recall),percent(row.f1),row.total??'—'])tr.append(tableCell(value));body.append(tr);if(row.confusion_matrix){const block=document.createElement('div'),title=document.createElement('h3');title.textContent=(row.display_label||row.label)+' · 混淆矩阵';block.append(title,matrixTable(row));$('confusion-matrices').append(block);}}
renderChart(result.rows);const saved=['saved_model_evaluation','qwen_dataset_evaluation'].includes(p.training_mode)&&e.status==='done';for(const [element,kind] of [['download-evaluation-summary','summary'],['download-evaluation-predictions','predictions']]){$(element).hidden=!saved;if(saved)$(element).href='/api/evaluations/'+e.id+'/download/'+kind;}}catch(e){error(e);}}
function renderChart(rows) {
    const chart = $('chart');
    chart.replaceChildren();
    if (!rows.length) {
        chart.append(node('p', '这条记录暂无指标', 'hint'));
        return;
    }
    chart.append(node('h2', '测试准确率'));
    for (const row of rows) {
        const line = node('div', '', 'score-line');
        const track = node('div', '', 'track');
        const fill = node('div', '', 'fill');
        fill.style.width = (row.test_acc ?? 0) * 100 + '%';
        track.append(fill);
        line.append(node('span', row.display_label || row.label), track, node('strong', percent(row.test_acc)));
        chart.append(line);
    }
}
$('experiment-select').onchange=refreshMetrics;$('btn-metrics').onclick=async()=>{await refreshLists();await refreshMetrics();};
async function init(){lockControls();try{config=await api('/config');updateInferenceMode();optionList('algo',Object.entries(config.algorithm_schemas).map(([id,s])=>[id,s.name]));algorithmFields();if(['auto','cpu','cuda'].includes(config.runtime.configured_device))$('runtime-device').value=config.runtime.configured_device;await refreshLists();await refreshMetrics();connected=true;}catch(e){error(e);}await refreshState();setInterval(refreshState,1200);}init();
