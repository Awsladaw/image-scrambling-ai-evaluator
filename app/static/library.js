const icons = {
    layers: 'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
    database: 'M4 6a8 3.5 0 1 0 16 0 8 3.5 0 1 0 -16 0 M4 6v12a8 3.5 0 0 0 16 0V6 M4 12a8 3.5 0 0 0 16 0',
    cpu: 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
    scan: 'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M2 12h20M9 8h6m-6 8h6',
    chart: 'M3 3v18h18M8 16v-5m5 5V5m5 11V8',
    monitor: 'M3 4h18v13H3zM12 17v4m-5 0h10',
    upload: 'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
    download: 'M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5',
    plus: 'M12 4v16M4 12h16',
    close: 'M6 6l12 12M6 18 18 6',
    search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6'
};
for (const element of document.querySelectorAll('[data-icon]')) {
    const path = icons[element.dataset.icon];
    element.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${path}"/></svg>`;
}

function displayName(item) {
    return item.name.split(' / ').at(-1).split(' · ')[0].replace(/（[^）]*张）$/, '');
}

function splitCount(item, split) {
    return Object.values(item.counts[split] || {}).reduce((a, b) => a + b, 0);
}

const splits = {train: '训练集', val: '验证集', test: '测试集'};
function totalCount(item) {
    return Object.keys(splits).reduce((sum, split) => sum + splitCount(item, split), 0);
}

function thumbnail(item, index) {
    const image = document.createElement('img');
    image.alt = '样图 ' + (index + 1);
    image.loading = 'lazy';
    image.onerror = () => image.replaceWith(node('span', '暂无样图', 'fallback'));
    image.src = '/api/datasets/' + encodeURIComponent(item.id) + '/sample/' + index;
    return image;
}

function node(tag, text, className = '') {
    const el = document.createElement(tag);
    el.className = className;
    el.textContent = text;
    return el;
}

function showVersion(item) {
    $('version-body').hidden = !item;
    $('choose-row').hidden = Boolean(item);
    $('version-id').textContent = item ? item.id.slice(-8) : '';
    if (!item) return;
    $('version-name').textContent = displayName(item);
    $('samples').replaceChildren(...[0, 1, 2, 3].map(i => thumbnail(item, i)));
    const total = totalCount(item);
    $('sample-total').textContent = total.toLocaleString() + ' 张';
    $('split-list').replaceChildren();
    $('split-bar').replaceChildren();
    for (const [key, label] of Object.entries(splits)) {
        const count = splitCount(item, key);
        const ratio = total ? count / total : 0;
        const bar = node('span', '', key);
        bar.style.width = ratio * 100 + '%';
        $('split-bar').append(bar);
        const row = node('div', '', key);
        row.append(node('dt', label), node('dd', count.toLocaleString()), node('dd', Math.round(ratio * 100) + '%'));
        $('split-list').append(row);
    }
}

function renderLibrary() {
    const filter = $('filters').querySelector('[aria-pressed=true]').dataset.kind;
    const query = $('dataset-search').value.trim().toLowerCase();
    const items = datasets.filter(item => (filter === 'all' || filter === item.kind)
        && (item.name + ' ' + item.id).toLowerCase().includes(query));
    const selected = items.find(item => item.id === $('dataset-export').value) || items[0];
    $('dataset-count').textContent = items.length;
    $('no-matches').hidden = items.length > 0;
    $('dataset-rows').replaceChildren();
    for (const item of items) {
        const row = node('button', '', 'list-row');
        const name = node('span', '', 'dataset-name');
        const title = node('span', displayName(item), 'row-title');
        title.title = item.name;
        const meta = node('small', (item.kind === 'original' ? '原图' : '置乱') + '  ·  ' + item.id.slice(-8));
        const description = node('span', '');
        description.append(title, meta);
        name.append(thumbnail(item, 0), description);
        const date = item.created_at ? new Date(item.created_at * 1000).toLocaleDateString('sv-SE') : '—';
        row.append(name, node('span', totalCount(item).toLocaleString()), node('span', date));
        row.setAttribute('aria-pressed', item === selected);
        row.onclick = () => {
            $('dataset-export').value = item.id;
            for (const button of $('dataset-rows').children) button.setAttribute('aria-pressed', button === row);
            datasetDetails();
            showVersion(item);
            if (matchMedia('(max-width:780px)').matches) {
                document.querySelector('.detail').scrollIntoView({block: 'start'});
            }
        };
        $('dataset-rows').append(row);
    }
    if (selected) $('dataset-export').value = selected.id;
    datasetDetails();
    showVersion(selected);
}

document.getElementById('dataset-search').oninput = renderLibrary;
for (const button of document.querySelectorAll('[data-kind]')) {
    button.onclick = () => {
        for (const other of button.parentElement.children) other.setAttribute('aria-pressed', button === other);
        renderLibrary();
    };
}
for (const action of ['import', 'create']) {
    const dialog = document.getElementById(action + '-dialog');
    document.getElementById('open-' + action).onclick = () => {
        const current = chosen('dataset-export');
        if (action === 'create' && current?.kind === 'original') {
            $('source-dataset').value = current.id;
            datasetDetails();
        }
        dialog.showModal();
    };
    dialog.querySelector('.close').onclick = () => dialog.close();
    dialog.addEventListener('close', () => {
        dialog.querySelector('.dialog-error').textContent = '';
        if (action === 'create') $('preview-images').hidden = true;
    });
}
window.addEventListener('hashchange', () => document.querySelector('dialog[open]')?.close());
