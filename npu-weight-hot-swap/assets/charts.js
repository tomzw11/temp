(function () {
  var rootStyle = getComputedStyle(document.documentElement);
  var ink = rootStyle.getPropertyValue('--ink').trim();
  var muted = rootStyle.getPropertyValue('--muted').trim();
  var rule = rootStyle.getPropertyValue('--rule').trim();
  var seg1 = rootStyle.getPropertyValue('--seg1').trim();
  var seg2 = rootStyle.getPropertyValue('--seg2').trim();
  var seg3 = rootStyle.getPropertyValue('--seg3').trim();
  var seg4 = rootStyle.getPropertyValue('--seg4').trim();
  var seg5 = rootStyle.getPropertyValue('--seg5').trim();
  var bg2 = rootStyle.getPropertyValue('--bg2').trim();

  var el = document.getElementById('chart-breakdown');
  if (!el || typeof echarts === 'undefined') return;

  var chart = echarts.init(el, null, { renderer: 'svg' });

  var categories = ['冷重启基线', '权重缓存重启'];
  var X_MAX = 200;
  var GRID = { left: 116, right: 28, top: 36, bottom: 32 };
  var BAR_WIDTH = 34;

  var labelBase = {
    show: true,
    position: 'inside',
    fontSize: 11,
    fontWeight: 600,
    fontFamily: 'inherit'
  };

  var option = {
    animation: false,
    backgroundColor: 'transparent',
    grid: GRID,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(16,24,40,0.04)' } },
      appendToBody: true,
      backgroundColor: bg2,
      borderColor: rule,
      borderWidth: 1,
      textStyle: { color: ink, fontSize: 12, fontFamily: 'inherit' },
      formatter: function (params) {
        var idx = params[0].dataIndex;
        var total = idx === 0 ? 188.3 : 53.2;
        var lines = ['<strong>' + categories[idx] + ' · 合计 ' + total + 's</strong>'];
        params.forEach(function (p) {
          if (p.value > 0) {
            var pct = ((p.value / total) * 100).toFixed(1);
            lines.push(p.marker + ' ' + p.seriesName + '：' + p.value + 's（' + pct + '%）');
          }
        });
        return lines.join('<br/>');
      }
    },
    xAxis: {
      type: 'value',
      max: X_MAX,
      name: '秒',
      nameTextStyle: { color: muted, fontSize: 11, fontFamily: 'inherit', padding: [0, 0, 0, 2] },
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: muted, fontSize: 11, fontFamily: 'inherit' },
      splitLine: { lineStyle: { color: rule, type: 'dashed' } }
    },
    yAxis: {
      type: 'category',
      data: categories,
      inverse: true,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: ink, fontSize: 13, fontWeight: 600, fontFamily: 'inherit', margin: 14 }
    },
    series: [
      {
        name: '权重 + 启动',
        type: 'bar',
        stack: 'total',
        barWidth: BAR_WIDTH,
        data: [105, 0],
        itemStyle: { color: seg1 },
        label: Object.assign({ color: '#ffffff', formatter: function (p) { return p.value > 0 ? '105s' : ''; } }, labelBase),
        emphasis: { disabled: true }
      },
      {
        name: '图捕获',
        type: 'bar',
        stack: 'total',
        barWidth: BAR_WIDTH,
        data: [38, 0],
        itemStyle: { color: seg2 },
        label: Object.assign({ color: ink, formatter: function (p) { return p.value > 0 ? '38s' : ''; } }, labelBase),
        emphasis: { disabled: true }
      },
      {
        name: '评测',
        type: 'bar',
        stack: 'total',
        barWidth: BAR_WIDTH,
        data: [45, 0],
        itemStyle: { color: seg3 },
        label: Object.assign({ color: ink, formatter: function (p) { return p.value > 0 ? '45s' : ''; } }, labelBase),
        emphasis: { disabled: true }
      },
      {
        name: '更新 / 启动',
        type: 'bar',
        stack: 'total',
        barWidth: BAR_WIDTH,
        data: [0, 31.4],
        itemStyle: { color: seg4 },
        label: Object.assign({ color: '#ffffff', formatter: function (p) { return p.value > 0 ? '31.4s' : ''; } }, labelBase),
        emphasis: { disabled: true }
      },
      {
        name: '评测 / sweep',
        type: 'bar',
        stack: 'total',
        barWidth: BAR_WIDTH,
        data: [0, 21.8],
        itemStyle: { color: seg5, borderRadius: [0, 4, 4, 0] },
        label: Object.assign({ color: ink, formatter: function (p) { return p.value > 0 ? '21.8s' : ''; } }, labelBase),
        emphasis: { disabled: true }
      }
    ]
  };

  chart.setOption(option);

  var measureCanvas = document.createElement('canvas');
  var measureCtx = measureCanvas.getContext('2d');
  var bodyFont = getComputedStyle(document.body).fontFamily;
  var annFont = '500 11px ' + bodyFont;

  var annotations = [
    { bar: 0, start: 0, end: 105, color: seg1, text: '权重 + 启动' },
    { bar: 0, start: 105, end: 143, color: seg2, text: '图捕获' },
    { bar: 0, start: 143, end: 188.3, color: seg3, text: '评测' },
    { bar: 1, start: 0, end: 31.4, color: seg4, text: '更新 / 启动' },
    { bar: 1, start: 31.4, end: 53.2, color: seg5, text: '评测 / sweep' }
  ];

  function buildAnnotations() {
    var w = chart.getWidth();
    var h = chart.getHeight();
    var plotW = w - GRID.left - GRID.right;
    var plotH = h - GRID.top - GRID.bottom;
    var rowH = plotH / categories.length;
    measureCtx.font = annFont;

    var elements = [];
    var lastRightByBar = {};
    annotations.forEach(function (a, i) {
      var cx = GRID.left + (((a.start + a.end) / 2) / X_MAX) * plotW;
      var textW = measureCtx.measureText(a.text).width;
      var dot = 8;
      var gap = 5;
      var groupW = dot + gap + textW;
      var left = cx - groupW / 2;
      if (left < GRID.left) left = GRID.left;

      var level = 0;
      if (lastRightByBar[a.bar] !== undefined && left < lastRightByBar[a.bar] + 6) {
        level = 1;
      }
      lastRightByBar[a.bar] = left + groupW;

      var rowCenterY = GRID.top + rowH * (a.bar + 0.5);
      var textBottomY = rowCenterY - BAR_WIDTH / 2 - 8 - level * 14;

      elements.push({
        id: 'ann-dot-' + i,
        type: 'rect',
        silent: true,
        shape: { x: left, y: textBottomY - dot, width: dot, height: dot, r: 2 },
        style: { fill: a.color }
      });
      elements.push({
        id: 'ann-text-' + i,
        type: 'text',
        silent: true,
        style: {
          x: left + dot + gap,
          y: textBottomY,
          text: a.text,
          fill: ink,
          fontSize: 11,
          fontWeight: 500,
          fontFamily: bodyFont,
          textAlign: 'left',
          textVerticalAlign: 'bottom'
        }
      });
    });
    return elements;
  }

  chart.setOption({ graphic: buildAnnotations() });

  window.addEventListener('resize', function () {
    chart.resize();
    chart.setOption({ graphic: buildAnnotations() });
  });
})();
