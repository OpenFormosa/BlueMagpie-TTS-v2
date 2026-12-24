// How the demo page talks to the Space: through Gradio's queue, with Gradio's own browser client.  The client also asks the
// surrounding huggingface.co page for the headers that let ZeroGPU count the visitor's GPU time.  The interface is that of
// serverTransport() in deploy/demo/web/index.html.
window.TTS_TRANSPORT = (() => {
  'use strict';
  let connecting = null, job = null;
  const connect = () => connecting || (connecting = import('./gradio-client.js').then(m => m.Client.connect(location.origin, {events: ['data', 'status']}))
    .catch(e => { connecting = null; throw e; }));
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  return {
    config: async () => (await fetch('demo-config')).json(),
    status: async () => null,                                                  // the queue is shown once a request is in it
    audio: async () => { throw new Error('the audio comes with the messages'); },
    ready() { connect().catch(() => {}); },
    async run(s, on) {
      let mine = null, ended = false;
      const end = f => { if (!ended) { ended = true; f(); } };
      try {
        const app = await connect();
        mine = job = app.submit('/synthesize', [JSON.stringify(s)]);
        for await (const m of mine) {
          if (job !== mine) return;
          if (m.type === 'data') {
            const x = JSON.parse(m.data[0]);
            if (x.audio) on.audio(bytes(x.audio));
            else if (x.status === 'running') on.state({status: 'running'});
            else end(() => on.state(x));                                       // done or error
          } else if (m.type === 'status') {
            if (m.stage === 'pending' && m.position != null) on.state({status: 'queued', position: m.position + 1, eta: m.eta});
            else if (m.stage === 'error') end(() => on.fail(/quota/i.test(m.message || '') ? '今天的免費 GPU 時間用完了。登入 Hugging Face 帳號可以再多用幾分鐘，也可以改用 tts.openformosa.com。' : '合成時發生錯誤，請再試一次。'));
            if (m.stage === 'complete' || m.stage === 'error') break;
          }
        }
        if (job === mine) end(() => on.fail('連線中斷了，請再試一次。'));
      } catch (e) { if (!mine || job === mine) end(() => on.fail('連不上伺服器，請檢查網路後再試。')); }
    },
    cancel() { const j = job; job = null; if (j) j.cancel(); },
  };
})();
