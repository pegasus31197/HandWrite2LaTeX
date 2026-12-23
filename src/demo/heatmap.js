// attention 熱力圖（gr.HTML 的 js_on_load）
//
// props.value：JSON 字串 {"note": 說明, "items": [{"label", "title", "src"}]}（src/demo/heatmap.py）
// 滑過、點選或用 ← → 切換符號；圖都已經在 value 裡，切換時不用再問伺服器。

const root = () => element.querySelector('.hme-heat');

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function draw() {
  const r = root();
  if (!r) return;
  let v;
  try { v = JSON.parse(props.value); } catch (e) { v = {}; }
  const items = v.items || [];
  r.innerHTML = '';
  if (items.length) {
    const row = el('div', 'syms');
    const img = el('img');
    const buttons = [];
    const select = (i) => {
      buttons.forEach((b, k) => b.classList.toggle('on', k === i));
      img.src = items[i].src;
      img.alt = `寫出第 ${i + 1} 個符號 ${items[i].title} 時的注意力`;
    };
    items.forEach((it, i) => {
      const b = el('button', 'sym', it.label);
      b.title = it.title;
      b.addEventListener('mouseenter', () => select(i));
      b.addEventListener('focus', () => select(i));
      b.addEventListener('click', () => select(i));
      b.addEventListener('keydown', (ev) => {
        const step = { ArrowLeft: -1, ArrowRight: 1 }[ev.key];
        if (!step || !buttons[i + step]) return;
        ev.preventDefault();
        buttons[i + step].focus();
      });
      buttons.push(b);
      row.appendChild(b);
    });
    r.appendChild(row);
    r.appendChild(img);
    select(0);
  }
  r.appendChild(el('div', 'note', v.note || ''));
}

draw();
watch('value', draw);
