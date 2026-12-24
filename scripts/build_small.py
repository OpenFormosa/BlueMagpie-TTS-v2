#!/usr/bin/env python3
"""build_small.py --text sentences.txt [--out assets/BlueMagpie-TTS-v2-small]: make the small bundle from the full one (docs/small.md).

  python scripts/build_small.py --text sentences.txt
  AF_BUNDLE=assets/BlueMagpie-TTS-v2-small python scripts/synth.py "今天天氣很好。" --device cpu -o out.wav

No training and no recordings.  The text encoder keeps its first --layers blocks; a linear map from their output (8-bit weights) to the states
of the full encoder is fitted by ridge regression on --text, one sentence per line: plain sentences of the kind that will be spoken,
Mandarin, Mandarin with English words, English.  A few thousand lines are enough.  Do not put the sentences of a test into it.
Voice descriptions (the system message of the prompt) are added from the word lists below; a second map is fitted for the two vectors the
renderer takes from them (small.StyleMap).
Runs on a CPU: about 15 minutes for 5,000 sentences on 4 cores, 8 GB of memory."""
import argparse, json, os, random, shutil, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
TEXT_FILES = ('config.json', 'configuration_barbet.py', 'modeling_barbet.py', 'megatron_long_context.py', 'tokenizer.json', 'chat_template.jinja', 'LICENSE', 'NOTICE', 'NOTICE.md')
SKIP = {'renderer.safetensors', 'codec32_semantic_vae.pt', 'voice_prior.pt', 'aligners', 'SHA256SUMS', 'README.md', 'README.en.md'}
# word lists for voice descriptions
WHO = ('年輕女性 年輕男性 中年女性 中年男性 年長女性 年長男性 小女孩 小男孩 少女 青年男子 老奶奶 老先生 女性 男性 女聲 男聲 女性新聞主播 男性新聞主播 女老師 男老師 廣播節目女主持人 '
       '廣播節目男主持人 女客服人員 男性旁白 女性旁白 二十多歲的女生 三十多歲的男生 四十多歲的女性 五十多歲的男性 六十多歲的阿姨 七十歲的阿公').split()
PITCH = '音高偏高 音高中等 音高偏低 聲音很高 聲音低沉 音調偏低 音調偏高 聲線較高 聲線較低'.split()
TIMBRE = '音色明亮清晰 音色溫暖 音色厚實 音色沙啞 音色清脆 音色柔和 音色渾厚 音色甜美 聲音有磁性 聲音溫柔 聲音單薄 帶點鼻音 聲音乾淨 聲音圓潤 氣音較多'.split()
ARTICULATION = '咬字清楚 咬字標準 咬字較鬆 咬字清晰有力 發音自然 字正腔圓 口齒清晰'.split()
RATE = '語速適中 語速偏快 語速偏慢 語速稍快 語速緩慢 說話很快 說話不疾不徐 節奏明快 節奏平穩'.split()
MANNER = ('自然的敘述語氣 播報式語調 像在聊天 像在說故事 像在上課講解 正式的演講語氣 語調平穩 語調輕鬆 抑揚頓挫明顯 語調起伏不大 口語化 親切地介紹 語氣堅定 語氣溫和 語氣嚴肅 語氣活潑 '
          '帶點笑意 輕聲細語 有說服力 語尾上揚').split()
EMOTION = '愉快 平靜 興奮 難過 生氣 緊張 驚訝 中性 疲倦 溫暖 自信 擔心 開朗 冷靜 感動'.split()


def descriptions(n, seed=0):
    """n different voice descriptions: half in the pattern of docs/inference.md, half as free lists"""
    r = random.Random(seed); out = {}
    some = lambda words, p: [r.choice(words)] if r.random() < p else []
    while len(out) < n:
        voice = some(WHO, .6) + some(PITCH, .6) + some(TIMBRE, .7) + some(ARTICULATION, .5) + some(RATE, .5); manner = some(MANNER, .9) + some(MANNER, .4); emotion = some(EMOTION, .6)
        if r.random() < .5:
            if voice and manner:
                out['說話者聲音：' + '，'.join(voice) + '。說話方式：' + '，'.join(manner) + '。' + ''.join(f'情緒：{e}。' for e in emotion)] = 1
        else:
            words = voice + manner + [r.choice(('情緒{}', '語氣{}', '聽起來很{}')).format(e) for e in emotion]
            if r.random() < .5:
                r.shuffle(words)
            if words:
                out[r.choice(('，', '，', '、')).join(words[:r.choice((2, 3, 9, 9))]) + r.choice(('。', '。', ''))] = 1
    return list(out)


def fit_style(full, cut, ids, lines, n=1500, rank=256, ridge=1000., weight=.3):
    """small.StyleMap by weighted ridge regression, cut down to `rank`: n descriptions, and n plain sentences in their place (weight
    `weight`: they add words that the lists do not have) -> (down, up, bias, share of the variance explained on held-out descriptions)"""
    import torch
    head = len(ids([{'role': 'user', 'content': '好'}])); sentences = [l for l in lines if 8 <= len(l) <= 45][:n]; P = []
    for d in descriptions(n, seed=1) + sentences:
        x = ids([{'role': 'system', 'content': d}, {'role': 'user', 'content': '好'}]); P.append(x[:len(x) - head + 1])      # the block of the description: tokens 1 .. shift
    X, Y = torch.zeros(len(P), 2 * full.config.hidden_size, dtype=torch.float64), torch.zeros(len(P), 2 * full.config.hidden_size, dtype=torch.float64)
    order = sorted(range(len(P)), key=lambda i: len(P[i]))
    for k in range(0, len(order), 32):
        part = order[k:k + 32]; b = torch.zeros(len(part), max(len(P[i]) for i in part), dtype=torch.long)
        for r, i in enumerate(part):
            b[r, :len(P[i])] = torch.tensor(P[i])
        with torch.inference_mode():
            for M, lm in ((X, cut), (Y, full)):
                h = lm.model(input_ids=b, use_cache=False, return_dict=True).last_hidden_state.double()
                for r, i in enumerate(part):
                    M[i] = torch.cat([h[r, 1:len(P[i])].mean(0), h[r, len(P[i]) - 1]])
    w = torch.ones(len(P), dtype=torch.float64); w[n:] = weight; held = torch.zeros(len(P), dtype=torch.bool); held[:n:15] = True

    def solve(I):
        x, y, v = X[I], Y[I], w[I][:, None]; mx, my = (v * x).sum(0) / v.sum(), (v * y).sum(0) / v.sum(); s = ((v * (x - mx) ** 2).sum(0) / v.sum()).sqrt().clamp_min(1e-3)
        Z = (x - mx) / s * v.sqrt(); A = Z.T @ torch.linalg.solve(Z @ Z.T + ridge * torch.eye(len(Z), dtype=torch.float64), (y - my) * v.sqrt())
        V = torch.linalg.svd(Z @ A, full_matrices=False)[2][:rank]; down = V @ A.T / s; return down, V.T, my - V.T @ (down @ mx)
    down, up, bias = solve(~held); y = Y[held]; share = 1 - float(((X[held] @ down.T @ up.T + bias - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    return *(x.float().contiguous() for x in solve(torch.ones_like(held))), share


def style_vectors(full, ids, description):
    """[1,2,W]: mean and last of the full encoder's states of the block of a description, as Engine.style_of takes them"""
    import torch
    x = ids([{'role': 'system', 'content': description}, {'role': 'user', 'content': '好'}]); n = len(x) - len(ids([{'role': 'user', 'content': '好'}]))
    with torch.inference_mode():
        h = full.model(input_ids=torch.tensor([x[:n + 1]]), use_cache=False, return_dict=True).last_hidden_state[0].float()
    return torch.stack([h[1:].mean(0), h[-1]])[None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--text', required=True, help='sentences for the linear map, one per line'); ap.add_argument('--out', default=str(REPO / 'assets/BlueMagpie-TTS-v2-small'))
    ap.add_argument('--bundle', default=os.environ.get('AF_BUNDLE', str(REPO / 'assets/BlueMagpie-TTS-v2'))); ap.add_argument('--text-lm', default=os.environ.get('AF_TEXT_LM', str(REPO / 'assets/barbet-1b-structured-sft')))
    ap.add_argument('--layers', type=int, default=12); ap.add_argument('--steps', type=int, default=4, help='Euler steps the small bundle uses by default')
    ap.add_argument('--pauses', choices=('model', 'punct'), help="where pauses go: 'model' = the timing model's plan, 'punct' = at punctuation marks only (default: 'model', with --layers 0 'punct')")
    ap.add_argument('--styles', help='file with voice descriptions, one per line, whose style vectors are computed by the full encoder and stored (small.save_styles)')
    ap.add_argument('--voice', help='.npy speaker embedding that stands in for the voice prior (default: the voice of one sentence made by the full model)')
    a = ap.parse_args(); os.environ.update(AF_BUNDLE=a.bundle, AF_TEXT_LM=a.text_lm)
    import numpy as np, torch
    from safetensors.torch import load_file, save_file
    sys.path[:0] = [str(REPO / 'src'), str(REPO / 'renderer-v5'), str(REPO / 'renderer-v4')]
    import small
    from barbet_speech.checkpoint_adapter import load_release
    from jinja2 import Environment, StrictUndefined
    src, lm_dir, out = Path(a.bundle).resolve(), Path(a.text_lm).resolve(), Path(a.out); t0 = time.time()
    if small.config(src):
        raise SystemExit(f'{src} is a small bundle already')
    if a.voice is None:
        from engine import Engine
        voice = Engine(device='cpu', prior=None).synth('今天的天氣很好，我們一起去公園走走吧。', seed=3)[1]['voice']
    else:
        voice = np.load(a.voice)
    if out.exists():
        raise SystemExit(f'{out} exists: remove it first')
    tmp = out.with_name(out.name + '.partial'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    for p in src.iterdir():                                 # everything that stays as it is
        if p.name not in SKIP and not p.name.startswith('.'):
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, tmp / p.name)
    np.save(tmp / 'default_voice.npy', np.asarray(voice, np.float32).reshape(-1))
    settings = dict(format=1, layers=a.layers, steps=a.steps, pauses=a.pauses or ('model' if a.layers else 'punct')); (tmp / small.CONFIG).write_text(json.dumps(settings))

    # renderer and VAE
    state = load_file(str(src / 'renderer.safetensors'))
    names = {k for k, v in state.items() if k.endswith('.weight') and v.ndim == 2 and (k.startswith('flow.') or '.ff.' in k)}      # the linear layers of the flow and of the score encoder's blocks
    save_file(small.pack(state, names), str(tmp / 'renderer.safetensors'), metadata={'format': 'pt'}); del state
    from semvae import load_semvae
    vae, _ = load_semvae(src / 'codec32_semantic_vae.pt'); args = torch.load(src / 'codec32_semantic_vae.pt', map_location='cpu', weights_only=False)['args']
    save_file(small.pack(vae.state_dict(), small.linear_names(vae)), str(tmp / 'codec32_semantic_vae.safetensors'), metadata={'format': 'pt', 'args': json.dumps(args if isinstance(args, dict) else vars(args))}); del vae
    print(f'renderer and VAE in 8 bits  ({time.time() - t0:.0f} s)', flush=True)

    # text encoder: the first blocks in 8 bits, then the map fitted on ITS output
    te = tmp / 'text_encoder'; te.mkdir()
    for n in TEXT_FILES:
        if (lm_dir / n).exists():
            shutil.copy2(lm_dir / n, te / n)
    (te / small.CONFIG).write_text(json.dumps(settings))
    full, tok = load_release(lm_dir, device='cpu'); full.requires_grad_(False).eval(); W = full.config.hidden_size
    keep = {k: v for k, v in full.state_dict().items() if k.startswith(('model.embed_tokens.', *(f'model.layers.{i}.' for i in range(a.layers))))}
    names = small.text_names(full.model) & set(keep); packed = small.pack(keep, names, half=False)
    write = lambda *maps: save_file(dict(packed, **dict(zip(('map.weight', 'map.bias', 'style.down', 'style.up', 'style.bias'), maps))), str(te / 'model.safetensors'), metadata={'format': 'pt'})
    nothing = torch.zeros(1, 2 * W), torch.zeros(2 * W, 1), torch.zeros(2 * W); write(torch.eye(W), torch.zeros(W), *nothing); cut, _ = small.load_text_encoder(te)
    tmpl = Environment(undefined=StrictUndefined).from_string((lm_dir / 'chat_template.jinja').read_text())
    ids = lambda m: tok.encode(tmpl.render(messages=m, add_generation_prompt=True, bos_token='<s>', eos_token='</s>'), add_special_tokens=False).ids
    lines = list(dict.fromkeys(l.strip() for l in open(a.text, encoding='utf-8') if l.strip())); random.Random(0).shuffle(lines)
    prompts = [ids([{'role': 'user', 'content': x}]) for x in lines]
    prompts += [ids([{'role': 'system', 'content': d}, {'role': 'user', 'content': x}]) for d, x in zip(descriptions(len(lines) // 8), lines)]
    held = set(range(0, len(prompts), 20)); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])); order = [i for i in order if len(prompts[i]) <= 512]
    n = 0; Sx = torch.zeros(W, dtype=torch.float64); Sy = Sx.clone(); G = torch.zeros(W, W, dtype=torch.float64); C = G.clone(); val = []
    for k in range(0, len(order), 16):                      # right padding: the encoder is causal, so the padding changes nothing before it
        part = order[k:k + 16]; T = max(len(prompts[i]) for i in part); b = torch.zeros(len(part), T, dtype=torch.long)
        for r, i in enumerate(part):
            b[r, :len(prompts[i])] = torch.tensor(prompts[i])
        with torch.inference_mode():
            y = full.model(input_ids=b, use_cache=False, return_dict=True).last_hidden_state.float(); x = cut.model(input_ids=b, use_cache=False, return_dict=True).last_hidden_state.float()
        for r, i in enumerate(part):
            xi, yi = x[r, :len(prompts[i])].double(), y[r, :len(prompts[i])].double()
            if i in held:
                val.append((xi, yi)); continue
            n += len(xi); Sx += xi.sum(0); Sy += yi.sum(0); G += xi.T @ xi; C += xi.T @ yi
        if k // 16 % 20 == 0:
            print(f'{k + len(part)} / {len(order)} prompts, {n} tokens  ({time.time() - t0:.0f} s)', flush=True)
    mx, my = Sx / n, Sy / n; G -= n * torch.outer(mx, mx); C -= n * torch.outer(mx, my); s = (G.diagonal() / n).sqrt().clamp_min(1e-3)
    G = G / s[:, None] / s[None]; C = C / s[:, None]; vx, vy = (torch.cat(v) for v in zip(*val)); best = None
    for lam in (1., 10., 100., 1000.):
        A = torch.linalg.solve(G + lam * torch.eye(W, dtype=torch.float64), C); err = float((((vx - mx) / s @ A - (vy - my)) ** 2).sum() / ((vy - my) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, lam, A)
    err, lam, A = best; w = (A / s[:, None]).T; state_map = w.float().contiguous(), (my - w @ mx).float()
    print(f'text encoder: {a.layers} blocks, the map explains {100 * (1 - err):.1f} % of the variance of the full states on held-out sentences (ridge {lam:g}, {n} tokens)')
    write(*state_map, *nothing); cut, _ = small.load_text_encoder(te); *style, share = fit_style(full, cut, ids, lines); write(*state_map, *style)
    print(f'voice descriptions: the second map explains {100 * share:.1f} % of the variance of their two vectors on held-out descriptions')
    if a.styles:
        small.save_styles(tmp / small.STYLES, {d: style_vectors(full, ids, d) for d in dict.fromkeys(l.strip() for l in open(a.styles, encoding='utf-8')) if d})
    tmp.rename(out); size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'{out}: {size / 1e9:.2f} GB  ({time.time() - t0:.0f} s)\nexport AF_BUNDLE={out}   (the small bundle brings its own text encoder: leave AF_TEXT_LM unset)')


if __name__ == '__main__':
    main()
