// With scripts off, the panels form a transcript in reading order.
function setupLoop() {
  const loop = document.querySelector('#loop');
  const controls = loop.querySelector('.controls');
  const [previous, next] = controls.querySelectorAll(':scope > button');
  const tabs = [...controls.querySelectorAll('[role="tab"]')];
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
  const status = loop.querySelector('[role="status"]');
  let current = 0;

  function show(index, focusTab = false) {
    if (!tabs[index]) return;
    current = index;
    tabs.forEach((tab, i) => {
      tab.tabIndex = i === current ? 0 : -1;
      tab.setAttribute('aria-selected', i === current);
      panels[i].hidden = i !== current;
    });
    previous.setAttribute('aria-disabled', current === 0);
    next.setAttribute('aria-disabled', current === tabs.length - 1);
    if (focusTab) tabs[current].focus();
    const speaker = panels[current].querySelector('.speaker strong').textContent;
    status.textContent = `Step ${current + 1} of ${tabs.length}, ${speaker}, ${tabs[current].textContent.replace(/^\d+\s*/, '')}`;
  }

  tabs.forEach((tab, i) => {
    panels[i].setAttribute('role', 'tabpanel');
    panels[i].setAttribute('aria-labelledby', tab.id);
    panels[i].tabIndex = 0;
    tab.addEventListener('click', () => show(i));
    tab.addEventListener('keydown', event => {
      const target = {
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
        Home: 0, End: tabs.length - 1
      }[event.key];
      if (target !== undefined) {
        event.preventDefault();
        show(target, true);
      }
    });
  });
  previous.addEventListener('click', () => show(current - 1));
  next.addEventListener('click', () => show(current + 1));
  controls.hidden = false;
  show(0);
}

function element(tag, text, name) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  node.textContent = text;
  return node;
}

// The table is the source for all shared release dates and judge scores.
// Pre-filled figures preserve the Task 2 view and comparisons without scripts.
function setupResults() {
  const details = document.querySelector('#systems');
  const table = details.querySelector('table');
  const rows = [...table.tBodies[0].rows];
  const systems = rows.map(row => {
    const [name, type, date, one, two] = [...row.cells].map(cell => cell.textContent);
    return {name, type, date, scores: [Number(one), Number(two)], key: row.dataset.model};
  });
  const series = Object.fromEntries(systems.filter(s => s.key).map(s => [s.key, s.scores]));
  // This comparison belongs to the stage figure alone.
  series.audit = [...document.querySelectorAll('.audit .score')].map(node => Number(node.textContent));
  document.querySelectorAll('[data-score]').forEach(span => {
    const [, key, task] = span.dataset.score.match(/(\w+)([12])/);
    span.textContent = series[key][task - 1].toFixed(1);
  });

  function difference(to, from, suffix = '') {
    const delta = to - from;
    return '(' + (delta < 0 ? '−' : '+') + Math.abs(delta).toFixed(1) + suffix + ')';
  }
  document.querySelectorAll('.chart').forEach(chart => {
    chart.querySelectorAll('.group').forEach((group, i) => {
      const gain = group.querySelector('.task .gain');
      if (gain) gain.textContent = difference(series.trained[i], series.base[i]);
      group.querySelectorAll('[data-series]').forEach(row => {
        const key = row.dataset.series;
        const value = series[key][i];
        row.querySelector('.score').textContent = value.toFixed(1);
        row.querySelector('.bar').style.width = value / 80 * 100 + '%';
        const change = row.querySelector('.delta');
        if (!change) return;
        const reference = key === 'audit' ? series.trained[i] : series.base[i];
        change.textContent = difference(value, reference, key === 'audit' ? ' vs ABForge-8B' : '');
        change.classList.toggle('loss', value < reference);
        change.classList.toggle('gain', value >= reference);
      });
    });
  });
  document.querySelectorAll('.person .bar').forEach(bar => {
    bar.style.width = bar.parentNode.nextElementSibling.textContent + '%';
  });
  const bands = [...document.querySelectorAll('.band')];
  const counts = [...document.querySelectorAll('#corpus .funnel strong')].map(el =>
    Number(el.textContent.replaceAll(',', '')));
  bands.forEach((band, i) => band.style.setProperty('--width', counts[i] / counts[0] * 100 + '%'));
  const split = document.querySelector('.split');
  split.style.setProperty('--retained', bands[2].style.getPropertyValue('--width'));
  split.style.setProperty('--sft', counts[3] / counts[2] * 100 + '%');
  setupScatter(systems);

  // On phones, open on the two scores with model names pinned at the left.
  const scroller = details.querySelector('.scroll');
  const hint = details.querySelector('.table-help');
  let viewed = false;
  function fitTable() {
    if (!details.open) return;
    hint.hidden = scroller.scrollWidth <= scroller.clientWidth;
    if (!viewed && matchMedia('(max-width: 680px)').matches) {
      scroller.scrollLeft = scroller.scrollWidth;
    }
    viewed = true;
  }
  details.addEventListener('toggle', fitTable);
  window.addEventListener('resize', fitTable);
  document.fonts.ready.then(fitTable);

  const headers = [...table.tHead.rows[0].cells];
  headers.slice(2).forEach(header => {
    const column = header.cellIndex;
    const button = element('button', header.textContent);
    button.type = 'button';
    button.setAttribute('aria-label', 'Sort by ' + header.textContent);
    header.replaceChildren(button);
    button.addEventListener('click', () => {
      const ascending = header.getAttribute('aria-sort') === 'descending';
      headers.forEach(th => th.removeAttribute('aria-sort'));
      header.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
      const sorted = [...rows].sort((a, b) => {
        const x = a.cells[column].textContent;
        const y = b.cells[column].textContent;
        const delta = column === 2 ? x.localeCompare(y) : Number(x) - Number(y);
        return ascending ? delta : -delta;
      });
      table.tBodies[0].append(...sorted);
    });
  });
}

// Positions use elapsed calendar months and a broken 40–90 score axis.
// The only horizontal adjustments are small fixed offsets within release cohorts.
function setupScatter(systems) {
  const plot = document.querySelector('.plot');
  const points = [...plot.querySelectorAll('.point')];
  const toggle = document.querySelector('.switch');
  const buttons = [...toggle.querySelectorAll('button')];
  const output = document.querySelector('#release output');
  const abforge = systems.find(s => s.key === 'trained');
  const x = date => {
    const [year, month] = date.split('-').map(Number);
    return ((year - 2025) * 12 + month - 3) / 21 * 100 + '%';
  };
  const y = score => (score - 40) / 50 * 100 + '%';
  let active;

  function highlight(point) {
    if (active === point) return;
    active?.classList.remove('active');
    active = point;
    active?.classList.add('active');
    output.hidden = !active;
    output.textContent = active ? active.getAttribute('aria-label') : '';
  }

  function draw(index) {
    highlight(null);
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
    plot.dataset.task = index + 1;
    plot.style.setProperty('--level', y(abforge.scores[index]));
    plot.style.setProperty('--released', x(abforge.date));
    points.forEach(point => {
      const {name, date, scores} = systems[point.dataset.row];
      point.style.setProperty('--x', x(date));
      point.style.setProperty('--y', y(scores[index]));
      point.setAttribute('aria-label', [name, date, scores[index].toFixed(1)].join(' · '));
    });
  }

  // Find the closest marker inside a 44 px target, even in dense clusters.
  function inspect(event) {
    let closest = null;
    let distance = 22;
    for (const point of points) {
      const box = point.getBoundingClientRect();
      const d = Math.hypot(box.left + box.width / 2 - event.clientX, box.top + box.height / 2 - event.clientY);
      if (d <= distance) {
        distance = d;
        closest = point;
      }
    }
    if (event.target.closest('.point-name')) closest = event.target.closest('.point');
    if (event.type === 'pointerdown' && closest) closest.focus({preventScroll: true});
    highlight(closest || points.find(point => point.matches(':focus-visible')));
  }

  points.forEach(point => {
    point.addEventListener('focus', () => highlight(point));
    point.addEventListener('blur', () => highlight(null));
  });
  plot.addEventListener('pointermove', inspect);
  plot.addEventListener('pointerdown', inspect);
  plot.addEventListener('pointerleave', event => {
    if (event.pointerType !== 'touch') highlight(points.find(point => point.matches(':focus-visible')));
  });
  plot.addEventListener('keydown', event => {
    if (event.key === 'Escape') highlight(null);
  });
  buttons.forEach((button, index) => button.addEventListener('click', () => draw(index)));
  draw(1);
  toggle.hidden = false;
}

function setupCopy(button) {
  const code = button.closest('.listing').querySelector('code');
  const status = button.querySelector('span');
  let timer;
  button.hidden = false;
  button.addEventListener('click', async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = 'Copied!';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Selected — copy manually';
    }
    timer = setTimeout(() => { status.textContent = 'Copy'; }, 2400);
  });
}

setupLoop();
setupResults();
document.querySelectorAll('.copy').forEach(setupCopy);

// Keep the section marker in sync even when opening the long results table.
const contents = [...document.querySelectorAll('.contents a')];
const sections = contents.map(link => document.querySelector(link.hash));
let active;
function markSection() {
  const threshold = window.innerHeight * 0.25;
  const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const index = bottom ? contents.length - 1 :
    sections.filter(section => section.getBoundingClientRect().top <= threshold).length - 1;
  if (active === contents[index]) return;
  active?.removeAttribute('aria-current');
  active = contents[index];
  active?.setAttribute('aria-current', 'location');
}
window.addEventListener('scroll', markSection, {passive: true});
window.addEventListener('resize', markSection);
markSection();
