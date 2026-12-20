/* 模块切换只改变显示，保留表单选择及正在运行的后台任务。 */
(() => {
  const modules = {
    generation: '数据集',
    training: '模型训练',
    inference: '识别与评估',
    results: '实验结果',
  };
  const links = document.querySelectorAll('[data-module]');

  function showModule(focus = false) {
    const requested = location.hash.slice(1);
    const current = Object.hasOwn(modules, requested) ? requested : 'generation';
    if (requested !== current) history.replaceState(null, '', '#' + current);
    for (const id of Object.keys(modules)) {
      document.getElementById(id).hidden = id !== current;
    }
    for (const link of links) {
      const active = link.dataset.module === current;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    const title = document.getElementById('page-title');
    title.textContent = modules[current];
    document.title = modules[current] + ' · 图像置乱实验平台';

    const inference = current === 'inference';
    const taskPanel = document.getElementById('task-panel');
    const notice = document.getElementById('task-notice');
    const stop = document.getElementById('btn-stop-task');
    taskPanel.hidden = inference;
    if (inference) {
      document.getElementById('inference-status').append(notice);
      document.getElementById('inference-stop').append(stop);
    } else {
      taskPanel.append(notice, stop);
    }
    const trainingRuntime = document.getElementById('training-runtime');
    const runtime = document.getElementById('runtime-panel');
    trainingRuntime.hidden = current !== 'training';
    (inference ? document.getElementById('inference-runtime') : trainingRuntime).append(runtime);
    if (focus) {
      title.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: 'instant' });
    }
  }

  // 支持刷新保留当前模块、直达链接和浏览器前进/后退。
  window.addEventListener('hashchange', () => showModule(true));
  showModule();
})();
