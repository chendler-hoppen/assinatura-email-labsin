"""
Gera o GIF animado do logo LabSIN/LabMASSA (gota com bolhas subindo + brilho em movimento).

Uso:  python tools/gerar_gif.py
Saida: img/logo_animado.gif

Como funciona: o PNG do logo e usado como base. Dentro da gota, as bolhas e o brilho
originais sao removidos (o degradê azul e reconstruído por ajuste matemático) e depois
redesenhados frame a frame. O resto do logo permanece pixel a pixel igual ao original.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'img', 'logo_lateral_resumida.png')
HL_MODE = os.environ.get('HL_MODE', 'combinado')   # respira | flutua | varredura | combinado | arco
OUT = os.environ.get('OUT_GIF') or os.path.join(ROOT, 'img', 'logo_animado.gif')

OUT_WIDTH = 720        # largura do GIF (exibido a 360 px => nitido em telas retina)
FRAMES = 48            # frames por ciclo
FRAME_MS = 80          # duracao de cada frame (48 x 80 ms = 3,84 s por ciclo)
SS = 4                 # supersampling do desenho da gota

CX, CY = 565.0, 328.0  # centro da gota no PNG original
R_IN = 126.5           # raio interno (area do degradê, dentro do aro azul claro)

# ---------------------------------------------------------------- base
im = Image.open(SRC).convert('RGBA')
bg = Image.new('RGBA', im.size, 'white')
bg.alpha_composite(im)
base = np.asarray(bg.convert('RGB')).astype(float)
H, W, _ = base.shape

yy, xx = np.mgrid[0:H, 0:W]
dist = np.hypot(xx - CX, yy - CY)
disc = dist < R_IN - 1.5

# ---------------------------------------------------------------- ajuste do degradê (quadrático em x,y)
def feats(x, y):
    u, v = (x - CX) / R_IN, (y - CY) / R_IN
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)

F = feats(xx, yy)
outlier = np.zeros((H, W), bool)
coef = None
for _ in range(5):
    use = disc & ~outlier
    A = F[use]
    coef = [np.linalg.lstsq(A, base[..., c][use], rcond=None)[0] for c in range(3)]
    model = np.stack([F @ k for k in coef], axis=-1)
    res = np.abs(base - model).sum(axis=-1)
    outlier = ndi.binary_dilation((res > 14) & disc, iterations=3)

model = np.clip(model, 0, 255)
err = np.abs(base - model).sum(axis=-1)[disc & ~outlier]
print('erro medio do degrade (fora de bolhas/brilho): %.2f' % err.mean())

# ---------------------------------------------------------------- bolhas e brilho originais
lab, n = ndi.label(outlier)
hl_mask = np.zeros((H, W), bool)
bubbles = []
for i in range(1, n + 1):
    m = lab == i
    ys, xs = np.nonzero(m)
    if m.sum() < 30:
        continue
    cyy, cxx = ys.mean(), xs.mean()
    if cyy < CY - 30:                       # regiao superior => brilho
        hl_mask |= m
    else:                                   # bolha
        # a mascara foi dilatada em 3 px: o raio real e sqrt(area/pi) - 3
        r = np.sqrt(m.sum() / np.pi) - 3 - 0.1
        bubbles.append((cxx, cyy, r))
bubbles.sort(key=lambda b: -b[2])
print('bolhas detectadas:', [(round(x), round(y), round(r, 1)) for x, y, r in bubbles])

# brilho: elipse via momentos (mascara dilatada => erode de volta)
hl = ndi.binary_erosion(hl_mask, iterations=3)
ys, xs = np.nonzero(hl)
hcx, hcy = xs.mean(), ys.mean()
cov = np.cov(np.stack([xs - hcx, ys - hcy]))
ev, evec = np.linalg.eigh(cov)
h_ry, h_rx = 2 * np.sqrt(ev)              # semi-eixos (elipse uniforme: 2*sigma)
h_ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))
print('brilho: centro (%.0f,%.0f) semi-eixos %.0f x %.0f  angulo %.0f' % (hcx, hcy, h_rx, h_ry, h_ang))
hl_color = base[hl].mean(axis=0)
hl_light = base[hl].max(axis=0)
bub_color = np.array([100, 226, 255.0])
# cor real das bolhas (centro da maior)
bx, by, br = bubbles[0]
bub_color = base[int(by), int(bx)]
print('cor bolha', bub_color, 'cor brilho', hl_color)

# ---------------------------------------------------------------- recorte da gota (regiao animada)
PAD = 6
x0, y0 = int(CX - 138 - PAD), int(CY - 138 - PAD)
x1, y1 = int(CX + 138 + PAD), int(CY + 138 + PAD)
bw, bh = x1 - x0, y1 - y0

# fundo do disco reconstruido (sem bolhas/brilho), em alta resolucao
S = SS
gy, gx = np.mgrid[0:bh * S, 0:bw * S]
gxx = x0 + (gx + 0.5) / S - 0.5
gyy = y0 + (gy + 0.5) / S - 0.5
gF = feats(gxx, gyy)
gmodel = np.clip(np.stack([gF @ k for k in coef], axis=-1), 0, 255)
gdist = np.hypot(gxx - CX, gyy - CY)
clip = np.clip((R_IN - 0.5 - gdist) * S, 0, 1)      # mascara suave do disco

# --- bolhas: cada uma sobe e reaparece embaixo; k ciclos por loop (inteiro => loop perfeito)
Y_BOTTOM = CY + 112
Y_TOP = CY - 104
RISE = Y_BOTTOM - Y_TOP
rng = np.random.default_rng(7)
params = []
for i, (bx, by, br) in enumerate(bubbles):
    k = 1 if br > 9 else 2                              # pequenas sobem mais rapido
    phase0 = np.clip((Y_BOTTOM - by) / RISE, 0, 1)      # no frame 0 = posicao original
    params.append(dict(x=bx, r=br, k=k, ph=phase0, wob=3 + 2.5 * rng.random(),
                       wf=rng.integers(1, 3), wp=rng.random() * 2 * np.pi))

def draw_frame(t):
    """t em [0,1)."""
    # bolhas
    lay = Image.new('RGBA', (bw * S, bh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for p in params:
        ph = (p['k'] * t + p['ph']) % 1.0
        y = Y_BOTTOM - RISE * ph
        x = p['x'] + p['wob'] * np.sin(2 * np.pi * p['wf'] * t + p['wp'])
        # compensa o balanco para que o frame 0 coincida com o original
        x -= p['wob'] * np.sin(p['wp'])
        # entra e sai suavemente
        fade = min(1, ph / 0.12, (1 - ph) / 0.18)
        al = int(255 * max(0, fade))
        r = p['r'] * (0.92 + 0.08 * np.sin(2 * np.pi * (t * p['k'] + p['wp'])))
        px, py = (x - x0 + 0.5) * S, (y - y0 + 0.5) * S
        d.ellipse([px - r * S, py - r * S, px + r * S, py + r * S],
                  fill=tuple(int(c) for c in bub_color) + (al,))
    # ---- brilho (modo escolhido em HL_MODE)
    hl_lay = Image.new('L', (bw * S, bh * S), 0)
    mx, my, rot, sc, glow = hcx, hcy, h_ang, 1.0, 1.0
    if HL_MODE in ('respira', 'combinado'):          # brilho fixo que "respira" (escala e intensidade)
        sc = 1 + 0.05 * np.sin(2 * np.pi * t)
        glow = 0.93 + 0.07 * np.sin(2 * np.pi * t)
    elif HL_MODE == 'flutua':         # brilho com micro-oscilacao, como superficie liquida
        mx += 2.5 * np.sin(2 * np.pi * t); my += 2.0 * np.sin(2 * np.pi * t + 1.1)
        rot += 3 * np.sin(2 * np.pi * t + 0.5)
        glow = 0.95 + 0.05 * np.sin(2 * np.pi * t + 1.2)
    elif HL_MODE == 'arco':           # (versao anterior) percorre o arco superior
        s = 0.5 - 0.5 * np.cos(2 * np.pi * t)
        ang0 = np.arctan2(hcy - CY, hcx - CX); rad = np.hypot(hcx - CX, hcy - CY)
        ang = ang0 + np.radians(55) * s
        mx, my = CX + rad * np.cos(ang), CY + rad * np.sin(ang)
        rot = h_ang + np.degrees(ang - ang0)
    hd = Image.new('L', (int(2 * h_rx * S * 1.6) + 4, int(2 * h_ry * S * 1.6) + 4), 0)
    ex, ey = h_rx * S * sc, h_ry * S * sc
    cx_, cy_ = hd.width / 2, hd.height / 2
    ImageDraw.Draw(hd).ellipse([cx_ - ex, cy_ - ey, cx_ + ex, cy_ + ey], fill=255)
    hd = hd.rotate(-rot, resample=Image.BICUBIC, expand=True)
    hl_lay.paste(hd, (int((mx - x0 + 0.5) * S - hd.width / 2), int((my - y0 + 0.5) * S - hd.height / 2)))
    hlm = np.asarray(hl_lay).astype(float) / 255.0
    hl_rgb = np.empty((bh * S, bw * S, 3)); hl_rgb[...] = hl_color
    out = gmodel.copy()
    a_h = hlm[..., None] * glow
    bl = np.asarray(lay).astype(float)
    a_b = (bl[..., 3:4] / 255.0)
    out = out * (1 - a_b) + bl[..., :3] * a_b      # bolhas
    out = out * (1 - a_h) + hl_rgb * a_h           # brilho por cima (reflexo no vidro)
    halo = np.asarray(Image.fromarray((hlm * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(6 * S / 2))).astype(float) / 255.0
    out = out + (np.array([120, 215, 255.0]) - out) * (halo[..., None] * 0.18 * glow)

    # ---- varredura de luz: faixa diagonal suave que cruza a gota e descansa o resto do ciclo
    if HL_MODE in ('varredura', 'combinado'):
        T0, T1 = 0.10, 0.62                          # janela da varredura dentro do ciclo
        if T0 <= t <= T1:
            u = (t - T0) / (T1 - T0)
            u = u * u * (3 - 2 * u)                  # ease in-out
            ang = np.radians(-35)                    # direcao do deslocamento (diagonal)
            dx, dy = np.cos(ang), np.sin(ang)
            proj = (gxx - CX) * dx + (gyy - CY) * dy  # coordenada ao longo da diagonal
            pos = -R_IN * 1.25 + u * R_IN * 2.5
            w = 30.0
            band = np.exp(-((proj - pos) / w) ** 2)
            env = np.sin(np.pi * (t - T0) / (T1 - T0))   # surge e some nas bordas
            sheen = band * env * 0.22
            out = out + (np.array([225, 248, 255.0]) - out) * sheen[..., None]
        if HL_MODE == 'varredura_respira':
            pass

    # recorta no disco e reduz o supersampling
    out_full = out * clip[..., None]
    # compoe sobre o original (aro/grade intactos)
    orig = np.asarray(Image.fromarray(base[y0:y1, x0:x1].astype(np.uint8)).resize((bw * S, bh * S), Image.NEAREST)).astype(float)
    comp = orig * (1 - clip[..., None]) + out_full
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8)).resize((bw, bh), Image.LANCZOS)

# ---------------------------------------------------------------- monta frames
full_base = Image.fromarray(base.astype(np.uint8))
# recorte das margens brancas do PNG (conteudo ~ x 110-2399, y 52-711) com folga minima,
# para que a borda esquerda do logo alinhe ao pixel com o texto da assinatura
CROP = (104, 46, 2406, 718)
CW, CH = CROP[2] - CROP[0], CROP[3] - CROP[1]
scale = OUT_WIDTH / CW
OW, OH = OUT_WIDTH, int(round(CH * scale))
frames = []
for i in range(FRAMES):
    patch = draw_frame(i / FRAMES)
    f = full_base.copy()
    f.paste(patch, (x0, y0))
    frames.append(f.crop(CROP).resize((OW, OH), Image.LANCZOS))

# versao estatica (mesmo recorte e tamanho) usada quando a animacao esta desligada
full_base.crop(CROP).resize((OW, OH), Image.LANCZOS).save(os.path.join(ROOT, 'img', 'logo_assinatura.png'), optimize=True)

# paleta global unica (evita cintilacao entre frames)
# a paleta privilegia a gota (degradê suave + varredura de luz); o resto do logo usa o frame 0
bx0, by0 = int((x0 - CROP[0]) * scale), int((y0 - CROP[1]) * scale)
bx1, by1 = int((x1 - CROP[0]) * scale) + 1, int((y1 - CROP[1]) * scale) + 1
crops = [frames[k].crop((bx0, by0, bx1, by1)) for k in range(0, FRAMES, 2)] * 3
cw, ch = crops[0].size
stack = Image.new('RGB', (OW, OH + ch * ((len(crops) * cw) // OW + 1)))
stack.paste(frames[0], (0, 0))
per = OW // cw
for k, c in enumerate(crops):
    stack.paste(c, ((k % per) * cw, OH + (k // per) * ch))
pal = stack.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
# garante branco puro (senao o fundo do GIF fica levemente acinzentado no e-mail)
p = pal.getpalette()[:750]
cols = np.array(p).reshape(-1, 3)
wi = int(np.argmin(np.abs(cols - 255).sum(axis=1)))
p[wi * 3:wi * 3 + 3] = [255, 255, 255]
pal.putpalette(p)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
wi = q[0].getpixel((2, 2))            # indice usado pelo fundo branco
p[wi * 3:wi * 3 + 3] = [255, 255, 255]
for fr in q:
    fr.putpalette(p)
q[0].save(OUT, save_all=True, append_images=q[1:], duration=FRAME_MS, loop=0, optimize=False, disposal=1)
print('GIF salvo:', OUT, os.path.getsize(OUT) // 1024, 'KB', (OW, OH))

# previa do frame 0 vs original (para conferir)
prev = os.environ.get('PREVIEW_DIR')
if prev:
    frames[0].crop((bx0, by0, bx1, by1)).resize((bw, bh)).save(os.path.join(prev, 'f0.png'))
    frames[FRAMES // 2].crop((bx0, by0, bx1, by1)).resize((bw, bh)).save(os.path.join(prev, 'f24.png'))
    frames[FRAMES // 4].crop((bx0, by0, bx1, by1)).resize((bw, bh)).save(os.path.join(prev, 'f12.png'))
    Image.fromarray(base[y0:y1, x0:x1].astype(np.uint8)).save(os.path.join(prev, 'orig.png'))





