# Speedup PR-terv (2026-11-22)

## Áttekintés

Az összes ág neve elé `speedup-pr-20261119-` kerül, mindegyik az `origin/master` `40b7a546d`-re épül. 34 témaág van, plusz három összevont (`speedup-pr-20261119`: 8 CUDA/HIP commit; `-vulkan`: 28 commit; `-full`: 37 commit). Az összevontak csak tesztelésre valók, PR nem megy belőlük.

## Amit a két kiemelt témáról tudni kell

- **Intel VRAM-budget (`vulkan-intel-anv-vram-budget`)**: az Intel utolsó ~1,5 GB-ja. A Mesa ANV a B50-en 14219 MiB szabadot jelentett, pedig 15872 MiB foglalható. A fit ezért rétegeket vitt a CPU-ra. Az ág után 15798 MiB-et jelent (`GGML_VK_DRIVER_BUDGET=1` visszaadja a régit). A 27B IQ4_XS, `-c 128000`, `-ub 256` konfigurációnál így minden réteg a GPU-n marad, és a tg 5,0 → 8,5 t/s lett. Az ág 1 fájl, +20 sor.
- **iq4_nl, CUDA/HIP (`cuda-fa-iq4nl`)**: az upstream CUDA FA nem fordít `iq4_nl` kernelt, ezért `iq4_nl` KV-nál az attention a CPU-n fut. A 3090-en a Qwen3-14B pp512 68,7 → 2912 t/s, tg128 42 → 80,6 t/s lett. A 9B: pp512 410,8 → 4717 t/s. Ez okozza a visszatesztelés lassúságát is: a d16384-es base-futás több mint 1 óra 46 percig tartott. Az ág 1 commit, nagyrészt 7 soros kernelpéldány-fájl.
- **iq4_nl, Vulkan (`vulkan-fa-dequant-transpose-types`)**: a `q4_0`, `q4_1`, `q5_0`, `q5_1` és `iq4_nl` KV eddig tile-onként, a belső ciklusban dekvantált. Az ág önmagában a B50-en: 14B pp512 @d16384 `q4_0` 64,2 → 84,9 t/s (+32%), `iq4_nl` 52,3 → 85,2 (+63%); 9B pp512 @d8192 `iq4_nl` 373,8 → 499,2 (+34%). 6900 XT-n +30…+58% (az összevont ágon mérve). Intel Xe2-n a `vulkan-fa-f16-scratch-large-heads` ággal együtt az f16 scratch az Intel Xe FA kernelt is megkapja, így a kvantált KV prefillje eléri az f16-ét (B50, 14B pp512 @d16384: `iq4_nl` 52,3 → 206 t/s, `q4_0` 64,2 → 204, `q8_0` 85,2 → 207; 9B pp512 @d8192 `iq4_nl` 374 → 773).

## Jelmagyarázat

Az „Állapot” oszlop azt mutatja, mennyire megalapozott az ág. Az ikon szabálya: van-e ehhez az ághoz ebben a dokumentumban mért szám.

| Ikon | Jelentés |
|---|---|
| 🟢 | tesztelt (`test-backend-ops`, build), és van mért szám |
| 🟡 | tesztelt (`test-backend-ops`, build), de nincs bizonyított előny: nincs külön mért szám, vagy a mérés (B50) semleges, és másik kártya kell |
| 🔴 | nem tesztelhető (nincs hardver), csak build |
| 🟠 | mért regresszió: a javításig nem mehet fel |

PR-státusz, ha már megnyílt (az ikont ide cserélheted az Állapot oszlopban, vagy mellé írhatod): 📤 PR nyitva, 🔄 átdolgozás a review után, 🎉 beolvadt, ⛔ elutasítva.

A „Mért hatás” oszlopban a `—` azt jelenti, hogy az adott ághoz nem maradt meg mért érték. A „Megjegyzés” oszlop a 🟡, 🟠 és 🔴 ágaknál leírja, mi van még hátra; a 🟢 ágaknál `—`. A mért számok többsége az összevont ágon készült (base: `origin/master` 40b7a546d), ágankénti bontás csak ott van, ahol a leírás kifejezetten jelzi. A 2026-11-22-i B50 kör (Intel Arc Pro B50, Vulkan, ReBAR nélkül, BAR 256 MB, Mesa 26.2.6) ágankénti A/B-t adott az Intel-ágakra és a kis Vulkan ágakra: az ott szereplő számok ebből vannak (`test-backend-ops perf` mikro-mérés µs/run, illetve `llama-bench`, 9B = Qwen3.5-9B-UD-Q4_K_XL, GLM = GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL).

## Ágak témánként

### CUDA/HIP (közös `ggml-cuda` kód)

| Állapot | Ág | Tartalom | Mért hatás | Megjegyzés (mi van hátra) |
|:-:|---|---|---|---|
| 🟢 | `cuda-set-rows-warp` | kvantált `SET_ROWS`, 1 warp/blokk | 3090 (CUDA, `test-backend-ops perf -o SET_ROWS`, 1024×32768, azonos tesztbináris a base és az ág könyvtáraival, kétszer megismételve): `iq4_nl` 14,3 → 1,62 µs (−89%), `q8_0` 2,15 → 1,29 µs (−40%), `q4_0` 2,11 → 1,32 µs (−37%). `SET_ROWS` 191/191 teszt. Modellszinten külön nem választható szét (az `iq4_nl` KV-s számok a FA ágakkal együtt jönnek) | — (HIP-en elég a teszt) |
| 🟢 | `cuda-mmvq-rows` | MMVQ 4 sor/blokk `iq3_s`, `iq3_xxs`, `iq2_s` és `q3_K` típusokra; `iq3` rácsok shared memóriában | 3090 (CUDA, `perf -o MUL_MAT`, azonos tesztbináris): `iq3_s`/`iq3_xxs`/`iq2_s` n=1 −11…−21%, n=2 −7…−18%; `q3_K` n=1 −0…−10% (nagy mátrixnál −4…−17%), n=2 −9…−17%; n≥3 változatlan. `MUL_MAT` 2746/2746, `MUL_MAT_ID` 1077/1077. Modellszinten nincs hatás a Nemotron-3.5 IQ3_XXS MoE-n (tg128 199,2 → 200,1, mert MoE-nél az `MUL_MAT_ID` út dominál) | — (más arch-on, Turing/GCN/RDNA1, a 4 soros út a GENERIC táblára kapuzott; ezt nem mértem) |
| 🟢 | `cuda-fa-iq4nl` | FA `iq4_nl` KV cache-hez | lásd fent | — |
| 🟢 | `cuda-fa-gqa-vec` (az `iq4nl`-re épül) | FA vektor kernel több Q fejet dolgoz fel egy K/V fejhez, blokkonként; decode és MTP verify | 3090, `q8_0`/`q4_0` 14B, tg128@16k: +24/+27%; pp2@16k: +28/+34% | — |
| 🟢 | `cuda-fa-mma-quant` (az előző kettőre épül) | FA MMA kernel közvetlenül kvantált K/V-t olvas; decode és MTP verify | 9B tg@16k: +4…+5%; 27B `q8_0`: +7,9% | — |
| 🟢 | `hip-mmq-q4k-q5k` | RDNA2 és GCN dp4a MMQ `q4_K`/`q5_K`-hoz, előkombinált sub-block scale-lel | 6900 XT prefill: +0,3…+3,7% | — |
| 🟢 | `hip-mmq-rdna2-j128` (az előzőre épül) | J128 MMQ tile-ok `q4_K`/`q5_K`-hoz RDNA2-n | ugyanez | — |
| 🟢 | `hip-mmvq-rdna2-warps` | RDNA2 mat-vec 4 warppal `iq4_nl`, `iq4_xs`, `q4_K`, `q5_K`-hoz egy oszlopnál | tg: +1…+4% | — |
| 🟡 | `hip-q23k-hipblas` | RDNA2 dekvantálás + hipBLAS `q2_K`/`q3_K`-hoz nagy batchnél | tesztelt | A/B hiányzik a 6900 XT-n: `q2_K`/`q3_K` prefill (pp512, pp2048) az ág vs. `origin/master`, és a hipBLAS-ra váltás batch-küszöbének igazolása. Más RDNA2-kártyán (6700/6800) a küszöb nem igazolt. |
| 🟡 | `sched-input-staging` | graph inputok staged pufferen át, a backend pinned host bufferében | 3090, CUDA: 14B `-ngl 20` pp512 261,8 → 265,1, pp2 9,39 → 10,08, tg64 4,96 → 5,03; 27B `-ngl 30` pp512 151,2 / 151,4 / 151,8 (base / ág / ág+`GGML_SCHED_SYNC_INPUTS=1`), 3 váltakozó kör, ±0,4%. Vulkan, 3 váltakozó kör: 14B pp512 −0,1%, pp2 +1,1%, tg −2,1%. `test-backend-sched` rc=0 | Mérhető előny egyik kártyán sincs (B50, 3090 CUDA és Vulkan): a staging és a `GGML_SCHED_SYNC_INPUTS=1` ugyanazt adja. Közös scheduler-kód, ezért csak akkor menjen fel, ha 6900 XT-n vagy más PCIe-kapcsolaton előny mutatkozik; különben ne. |

A HIP-es 9B `q4_0` tg@16k 51,5 → 61,9 t/s (+20%) javulás valószínűleg nem a `hip-*` ágaktól jön, hanem a HIP-en is érvényes CUDA FA ágaktól (`cuda-fa-gqa-vec`, `cuda-fa-mma-quant`); ágankénti bontást nem mértem.

### Vulkan, általános és robusztusság

| Állapot | Ág | Tartalom | Mért hatás | Megjegyzés (mi van hátra) |
|:-:|---|---|---|---|
| 🟢 | `vulkan-intel-anv-vram-budget` | diszkrét Intel GPU-k szabad VRAM-jának jelentése Mesa ANV-vel | lásd fent | — |
| 🟡 | `vulkan-small-bar-vidmem` | host-visible VRAM csak akkor, ha a BAR a VRAM legalább felét lefedi (B50: BAR 256 MB) | B50: nincs mérhető hatás, szűk VRAM mellett sem. 27B IQ4_XS ub256 d32768: pp256 134,2 → 134,5, tg32 6,63 → 6,63 t/s (q8_0: pp256 136,6 → 137,3, tg32 6,42 → 6,42); 1200 és 1500 MiB VRAM-ballasttal d4096-nál pp256 265,5/266,8 vs 265,2/264,9, tg32 9,31/9,34 vs 9,30/9,32 (alapértelmezett vs. `GGML_VK_ALLOW_SMALL_BAR_VIDMEM=1`) | Gyorsulást nem lehet állítani: a B50-en a régi és az új út egyformán gyors. Csak robusztussági javításként érvelhető (a driver az ablakon túl rendszermemóriába teszi a host-visible allokációt, ez eGPU-n, Thunderboltnál lehet katasztrofális); ehhez Thunderbolt-os kártyán kell egy eset, ahol a régi út lassabb. Ha nincs ilyen, ne menjen fel. |
| 🟡 | `vulkan-oom-alloc-failed` | `GGML_STATUS_ALLOC_FAILED` OOM-nál graph compute közben, a processz kilövése helyett | B50 és 3090-en sem reprodukálható; az `-ngl 99` 27B IQ4_XS futások mind lefutottak | Ballasttal (B50: 1900–2500 MiB; 3090: 6000–9900 MiB, 50 MiB-es lépésekkel a 9800–9950 sávban) sem sikerült compute közbeni OOM-ot kiváltani. A sched reserve az OOM-ot a context felépítésekor elkapja (3090, 9950 MiB: mindkét bináris ugyanúgy `failed to allocate compute pp buffers`-szel áll le, rc=1); az ág a reserve utáni növekedést védi, ezt csak hibainjektálással (kényszerített `vk::OutOfDeviceMemoryError`) lehet előidézni, ballasttal nem. Teendő: injektált hibás teszt vagy NVIDIA/AMD kártyán olyan eset, ahol a scratch a reserve után nő (pl. a reserve-nél hosszabb prefill). |
| 🟡 | `vulkan-host-upload` | CPU-másolat kis async inputokra, staged DMA nem-pinned súlyokra | B50: 14B `-ngl 24` pp512 +1%, tg64 +2% (zaj); 3090 (rebar: 0), 3 váltakozó kör: 14B `-ngl 20` pp512 −0,2%, pp2 +1,4%, tg +1,0%; 27B `-ngl 30` pp512 −0,3%, tg +0,8%, pp2 −4,4% (3 futás, zajszint) | B50-en és 3090-en is semleges: ReBAR nélkül (mindkettő `rebar: 0`) a host-visible VRAM ablak kicsi, ezért a CPU-másolat és a staged DMA ág nem lép életbe. Kell egy kártya ReBAR-ral (6900 XT eGPU), részleges offload és nem-pinned súlyok mellett. A leírásban jelezni, hogy a hatás ReBAR-függő. |
| 🟢 | `vulkan-pool1d-reduce` | `pool_1d` nagy, nem átfedő ablakokra, egy workgroup/output | 7–89× gyorsabb (3090) | — |
| 🟢 | `vulkan-add-mul-vec4` | vec4 ADD/MUL összefüggő f32-re, ismétlődő sorral (bias, norm súly) | B50, `test-backend-ops perf`, ismételt sor, 512 sor: 4096 széles 123 → 14 µs (−89%), 2048 széles 62 → 8 µs, 5120 széles 168 → 57 µs; 1–8 sornál −10…−38%. Modellszinten nincs hatás (9B tg128 28,75 → 28,87, zaj) | — (a leírás csak a mikro-szintű gyorsulást állíthatja, modellszintűt nem; `ADD` 167/167, `MUL` 143/143 teszt rendben) |

### Vulkan, mat-vec és matmul

| Állapot | Ág | Tartalom | Mért hatás | Megjegyzés (mi van hátra) |
|:-:|---|---|---|---|
| 🟢 | `vulkan-iq4xs-matvec-byte-lookup` | `iq4_xs` mat-vec egy bájt mindkét nibble-jét egyszerre olvassa | B50 matvec: 237 → 197 µs; 27B tg: +9% | — |
| 🟢 | `vulkan-intel-iq2-iq3-matvec` | gyorsabb `iq2_s`/`iq2_xs`/`iq3_xxs` mat-vec Intel GPU-n | `iq2_s`: 220 → 171 µs; a többi változatlan | — |
| 🟢 | `vulkan-mmvq-int-2rows-nvidia` | 2 sor/workgroup az integer dot mat-vecben a legacy típusoknál és `iq4_xs`-nél NVIDIA-n | 3090 tg: +3…+6% (összevont ágon) | — |
| 🟡 | `vulkan-mmid-expert-tile` | `MUL_MAT_ID` tile a token/expert szám alapján, AMD-re kapuzva | — | A/B hiányzik a 6900 XT-n: MoE-modell prefillje vagy `test-backend-ops perf -o MUL_MAT_ID` az ág vs. `origin/master`. AMD-re kapuzott, más gyártón nem releváns. |
| 🟡 | `vulkan-mmq-rdna2-int-tile` | nagy integer dot MMQ tile RDNA2-n, coopmat nélkül | — | A/B hiányzik a 6900 XT-n (prefill, q4_0/q4_K/q8_0 súlyok) az ág vs. `origin/master`. Más AMD-generáción a tile-választás nem igazolt. |
| 🔴 | `vulkan-pascal-matmul-tile` → `vulkan-pascal-int-dot-mmid` | Pascal f32/f16 és integer dot matmul tile-ok; int-dot `MUL_MAT_ID` és MXFP4 matmul fp32-only eszközökön | nem tesztelhető, csak build | Pascal-kártya (pl. GTX 1080 Ti) nincs, csak a build ellenőrzött. Teendő: valaki Pascalon lefuttatja a `test-backend-ops` MUL_MAT/MUL_MAT_ID csomagot és a perfet; különben ne menjen fel. A második ág az elsőre épül, és fp32-only eszköz híján máshol nem tesztelhető. |

### Vulkan, flash attention

| Állapot | Ág | Tartalom | Mért hatás | Megjegyzés (mi van hátra) |
|:-:|---|---|---|---|
| 🟢 | `vulkan-fa-dequant-transpose-types` | dequant+transpose f16 scratch `q4_0`, `q4_1`, `q5_0`, `q5_1` és `iq4_nl` FA-hoz | B50, ágon külön: 14B pp512 @d16384 `q4_0` +32%, `iq4_nl` +63%; 9B pp512 @d8192 `q4_0` +12%, `iq4_nl` +34%, `q8_0` ±0; pp2/pp8/tg ±0. 6900 XT: +30…+58% prefill 16k mélységnél `iq4_nl`-lel (összevont ágon) 3090: semleges (9B pp512 @d16384 `q4_0` +2%, `iq4_nl` ±0; 14B `iq4_nl` ±0), mert a coopmat2 út saját dekvantálást használ. | — |
| 🟢 | `vulkan-fa-scratch-kv-chunks` | FA f16 KV scratch a szabad VRAM-on belül, KV-chunkokban, ha nem fér el; a chunk-kód külön pipeline-ban (512-es flag) | 27B + draft, 128k ctx: pp 77 → 451 t/s | — |
| 🟢 | `vulkan-fa-mask-barrier` | skalár FA egy workgroup subgroup-jait szinkronban tartja mind-nulla maszkú blokkoknál; csak AMD-n aktív (256-os flag) | RX 6900 XT f16: 77 → 24 ms NVIDIA (3090) a kapuzás után: semleges (ágon külön 9B pp512 @d16384 f16 3511 → 3498; az összevont ágon 14B 1842 → 1838). | — |
| 🟢 | `vulkan-fa-f16-scratch-large-heads` | MLA prefill kvantált KV cache-sel az f16 scratch-en, coopmat2-n is; az Intel Xe FA kernel is olvassa a scratchet | B50, ágon külön: hsk576 prefill (nb512, kv8192) q8_0 398 → 49 ms (8×); GLM pp512 @d8192 q8_0 19,0 → 170,0 t/s; 9B pp512 @d8192 q8_0 501 → 781 (+56%). `iq4_nl`/`q4_x`-nél a `dequant-transpose-types` is kell (önmagában az ág nem hoz: GLM `iq4_nl` 9,0 → 9,0), együtt: GLM `iq4_nl` 9,0 → 170,1 t/s, 9B `iq4_nl` 374 → 773. RTX 3090 coopmat2: 111 → 28,2 ms (korábbi mérés) 3090 (coopmat2), ágon külön: hsk576 prefill mikro `q8_0` 29,1 → 11,1 ms (−62%), GLM pp512 @d8192 `q8_0` 744 t/s. | A `q4_x`/`iq4_nl` előnyhöz a `vulkan-fa-dequant-transpose-types`-nak előbb be kell menni (a PR-sorrendben így van). `FLASH_ATTN_EXT` 5738/5738 a B50-en; a 3090 coopmat2 útját az Xe-módosítás nem érinti. |
| 🟢 | `vulkan-fa-gqa-token-share` | K/V olvasás megosztása a verify tokenek közt a skalár FA GQA úton | 3090 (coopmat2), ágon külön: 9B @d16384 pp2/pp4/pp8: f16 −1/+5/+4%, `q8_0` +7/+7/+8%, `q4_0` +3/+7/+8%, `iq4_nl` +2/+6/+4%, tg ±0. 27B (gqa 6): f16 pp2 +8%, pp4 +38%, kvantáltnál ±1%. Mikro hd256 g4 2–8 token −19…−40%; `q5_1` KV-nál +13…+23% (lassabb). 14B (hd128) ±0. B50: semleges | A `q5_1` KV-nál lassulást mértem (mikro nb2 292 → 360 µs, nb3 508 → 574); érdemes a leírásban jelezni, vagy a `q5_1`-et kizárni. Más kártyán (6900 XT, skalár FA) nincs mérve. |
| 🟢 | `vulkan-fa-cm1-token-share` (a `gqa-token-share`-re épül) | coopmat1 FA megosztja a K/V olvasást a verify tokenek közt Intel Xe2-n és NVIDIA-n | 3090: a `gqa-token-share` felett kicsi: 27B (gqa 6) `q4_0` pp2 +5%, `iq4_nl` +3%; mikro hd256 g6 nb2 `q4_0` 250 → 143 µs (−43%), `iq4_nl` 284 → 147 (−49%), f16/`q8_0` ±0. 9B ±0. B50 (Xe2): semleges | Hasznot csak a 6 fejes, kvantált KV-nál (pl. Qwen3.8-27B) láttam, és modellszinten ott is kicsi (+3…+5%). Mérlegelni, hogy megéri-e külön PR-nek; AMD-n nincs mérve. |
| 🟢 | `vulkan-intel-xe2-fa-decode` | Intel Xe2 decode/verify FA a skalár shaderen q4_0/q4_1/q5_1 K-ra, hosszabb split_k (csak n_rows<=4) | B50, ágon külön, 9B @d8192: q4_0 pp2 +13%, pp8 +28%, tg +8%; q8_0 +14%/+32%/+8%; iq4_nl +17%/+36%/+8%; pp512 és f16 ±0. Mikro (kv 20736, 1/2/3 token): q8_0 1717/3107/6079 → 850/1550/2140 µs, q4_1 1306/2570/4976 → 624/1035/1490, q5_1 1413/2769/5753 → 649/1173/1829, q4_0 1569/2732/5224 → 732/1210/1740, iq4_nl 2025/3442/6737 → 760/1398/2225. MLA prefill nem lassul (q8_0 396 vs 398 ms, iq4_nl 745 vs 731 ms). 14B (hd128) ±0: ezt az ág nem érinti | — |
| 🟢 | `vulkan-fa-nvidia-hd256-decode` | NVIDIA hd256 decode FA a skalár shaderen, n_rows-os tile-okkal | 3090 (coopmat2), hd256 gqa 4, kv 16384, 1…8 token, f16: 104/176/263/334/414/542/648/654 → 92/96/129/165/199/240/281/308 µs; `q8_0` 115…763 → 64…340, `iq4_nl` 122…846 → 71…442. 9B @d16384: pp8 +12%, pp4 +11%, tg +0,5…4%. 27B (gqa 6) összevont ágon: pp8 −20% → +5…7% a javítás után | Javítva (2026-11-23): a GQA split_k nem lépett életbe, ha a tokenek száma (5–8) nagyobb volt a csempe sorszámánál; ez 4×-es lassulást adott. A javítás a split_k feltételébe a hangolt csempét is felveszi (`FLASH_ATTN_EXT` 5693/5693). A T1200 (skalár) számai az ág leírásából valók, azt nem mértem újra. |
| 🔴 | `vulkan-fa-pascal-split` | FA decode split alakonként NVIDIA Pascalon | nem tesztelhető | Pascal-kártya kell (nincs); addig csak build. Teendő: Pascalon `FLASH_ATTN_EXT` teszt és decode-perf, különben ne menjen fel. |
| 🟡 | `vulkan-fa-rdna2-tiles` | RDNA2 f16 hd256 prefill és hd256 decode tile-ok a skalár FA-hoz; FA prefill tile AMD RDNA2-re | — | Ágankénti A/B hiányzik a 6900 XT-n: f16 hd256 prefill és decode az ág vs. `origin/master`. Más RDNA2-kártyán és más generáción a tile-választás nem igazolt. |
| 🟢 | `vulkan-fa-coopmat2-hd512-tiles` | 16 oszlopos, 128 szálas coopmat2 FA tile MLA decode-hoz; 16 key oszlop blokkonként hd512/576-hoz | 3090 (coopmat2), ágon külön: GLM pp512 @d16384 f16 398 → 959 t/s (+141%), `q8_0` 185 → 510 (+176%); GLM tg64 +3…8%; Bolt (hd512) pp512 4534 → 5511 (+22%), pp2 +6%. Mikro hsk576 prefill f16 11,0 → 6,1 ms (−45%), `q8_0` 29,1 → 11,1 (−62%), `iq4_nl` 46,6 → 12,3 (−74%) | Egy kellemetlen mikro-eset: hsk576 decode nb1 `q8_0` 159 → 209 µs (+32%), f16 +12%; modellszinten (GLM tg64) ez nem látszik (+3…8%), de a leírásban jelezni. |
| 🟠 | `vulkan-mla-decode-head-groups` | MLA decode több fejjel, mint egy sorblokk: K/V-t fejcsoportonként egyszer olvassa; csak `GGML_VK_FA_MLA_SPLIT=1`-gyel kapcsol be | B50: f16 2,4 → 14,4 ms (6× lassabb), `q8_0` 2,8 → 5,8 ms, `iq4_nl` 4,0 → 11,7 ms (`GGML_VK_FA_MLA_SPLIT=1` vs. 0); 3090: nincs hatás (GLM tg64 @d16384 split 0/1: `q8_0` 82,3/81,5, `iq4_nl` 64,9/65,2, f16 90,0/90,6; mikro f16 116/114 µs). Az ág eredeti számai (f16 3051 → 1297 µs) régebbi base-en készültek | **Egyik kártyán sincs nyeresége (B50: lassít, 3090: semleges), alapból ki van kapcsolva. Javaslat: ne menjen fel.** Csak akkor érdemes megtartani, ha a 6900 XT-n mérhető előny van (ott nincs mérve). |

Az Intel-ágak együtt (az új `-vulkan` csúcs vs. `origin/master`, B50, 2026-11-22): 9B @d8192 pp2 +15…17%, pp8 +28…35%, tg +9%, pp512 `q4_0` +73%, `q8_0` +55%, `iq4_nl` +107% (f16 ±0). 14B @d16384 pp512 `q4_0` 64,2 → 204 t/s (+218%), `q8_0` 85,2 → 207 (+143%), `iq4_nl` 52,3 → 206 (+294%); a 14B pp2/pp8/tg viszont −1…−3% (egy futás, `-r 1`; az `xe2-fa-decode` önmagában ±0, tehát zaj vagy egy másik ág okozza, ez nincs szétválasztva). A decode/verify nyereség az `xe2-fa-decode`-tól jön, a kvantált KV prefill nyeresége a `dequant-transpose-types` és az `fa-f16-scratch-large-heads` együttesétől (Xe FA kernel a scratchen); a `gqa-token-share` és a `cm1-token-share` a B50-en semleges, a `mla-decode-head-groups` pedig ott nem hoz semmit. GLM q8_0 @d16384 (összevont ág): pp512 86,0 t/s, tg64 11,6 t/s (a base tg64-e 6,11 t/s); `iq4_nl` pp512 86,5, tg64 8,2 t/s.

Az RTX 3090 (Vulkan, coopmat2) az új `-vulkan` csúcson vs. `origin/master`, 2026-11-23: 9B @d16384 pp2 +9…17%, pp4 +12…15%, pp8 +14%, tg +5…8%; 27B (gqa 6) pp2 +15…20%, pp4 +18…58%, pp8 +5…7%, tg +6…8%; 14B (hd128) ±0…+3% (pp512 −0,2%); GLM @d16384 pp512 f16 398 → 954 t/s (+140%), `q8_0` 185 → 939 (+408%), `iq4_nl` 109 → 929 (+750%), tg64 +7…12%; Bolt (hd512) pp512 +16%, tg +7%. Tesztek: `FLASH_ATTN_EXT` 5738/5738 (KV-chunk 256 móddal is), `MUL_MAT` 2610, `MUL_MAT_ID` 1197, `SET_ROWS` 319. CUDA (3090, az `origin/master` 40b7a546d ellen): 14B tg128 @d16384 `q8_0` 55,2 → 68,4 t/s (+24%), `q4_0` 54,4 → 69,4 (+28%), f16 ±0; pp512 ±0 (3 váltakozó kör); tesztek 191/2746/1077/4955.

## Javasolt PR-sorrend

Egyszerre 2–3 PR-t nyitnék, és mindegyik merge után rebase-elném a többit. Ez a reviewerek terhelése miatti ajánlásom, nem szabály.

1. **`vulkan-intel-anv-vram-budget`** – kicsi, egyetlen fájl, látványos eredmény (tg 5 → 8,5).
2. **`cuda-fa-iq4nl`** – azonnal gyorsítja a visszatesztelést, amint beolvad az upstreambe. A reviewereknek valószínűleg a fordítási idő lesz a legfontosabb (7 soros kernelpéldányok).
3. **`vulkan-oom-alloc-failed`**, és ha lesz hozzá bizonyíték, `vulkan-small-bar-vidmem` – kicsi robusztussági javítások, együtt mennek az 1. ággal. A small-bar ághoz a B50-en nincs mért előny.
4. **`vulkan-fa-dequant-transpose-types`** – a Vulkan `iq4_nl` és `q4`/`q5` KV gyorsítása, a tesztekkel együtt.
5. **Független mat-vec és kis ágak** – `vulkan-pool1d-reduce`, `vulkan-add-mul-vec4` (csak mikro-szintű állítással), `vulkan-iq4xs-matvec-byte-lookup`, `vulkan-intel-iq2-iq3-matvec`, `vulkan-mmvq-int-2rows-nvidia`, `vulkan-mmid-expert-tile`.
6. **CUDA kis ágak** – `cuda-set-rows-warp`, `cuda-mmvq-rows`.
7. **Vulkan FA, független ágak** – `vulkan-fa-mask-barrier`, `vulkan-intel-xe2-fa-decode`, `vulkan-fa-f16-scratch-large-heads`, `vulkan-fa-nvidia-hd256-decode`, `vulkan-fa-rdna2-tiles`, `vulkan-fa-coopmat2-hd512-tiles`, `vulkan-fa-scratch-kv-chunks`. A kv-chunks és a mask-barrier ugyanazt a sort bővíti a `flash_attn_base.glsl` Flags-listájában (256-os és 512-es bit). Amelyik később megy, ott triviális konfliktus lesz; tartsd meg mindkét sort. **Visszatartva:** `vulkan-mla-decode-head-groups` (a B50-en nincs nyereség, alapból ki van kapcsolva), amíg másik kártyán nincs mért előny.
8. **HIP** – `hip-mmvq-rdna2-warps`, `hip-q23k-hipblas`, majd `hip-mmq-q4k-q5k`, utána `hip-mmq-rdna2-j128`. A `vulkan-fa-rdna2-tiles` és a `vulkan-mmq-rdna2-int-tile` is RDNA2-specifikus, ezeket ide is lehet sorolni.
9. **Verify-sorozat** – `vulkan-fa-gqa-token-share`, utána `vulkan-fa-cm1-token-share`. A B50-en mindkettő semleges, ezért csak akkor, ha a 6900 XT / 3090 mérés nyereséget mutat. Ide jön a `cuda-fa-gqa-vec`, és legvégül a `cuda-fa-mma-quant` (1104 sor, a leginkább vitatott).
10. **Utolsónak, óvatosan** – `sched-input-staging` (közös scheduler, a B50-en nem mért előnyt) és `vulkan-host-upload`. A három Pascal-ágat (`vulkan-pascal-matmul-tile`, `vulkan-pascal-int-dot-mmid`, `vulkan-fa-pascal-split`) 1080 Ti nélkül nem tudtam tesztelni. Ezeket csak akkor adnám fel, ha valaki Pascalon ellenőrzi, különben maradjanak ki.

## Nyitott kérdések

- A három Pascal-ág maradjon-e a `-full` ágban, vagy kerüljön ki belőle?
- A mask-barrier NVIDIA-n a kapuzás után semleges (3090, 2026-11-23 mérve); az RX 6900 XT-t a kapuzás után még nem mértem újra (az AMD-út konstrukció szerint változatlan).
- `vulkan-mla-decode-head-groups`: a B50-en lassít, a 3090-en semleges, alapból ki van kapcsolva. Javaslat: ejtsük, ha a 6900 XT-n sem mutat nyereséget.
- A GLM q8_0 d16384 prefill (`-p 512 -n 0 -d 16384`) a javítások előtti `-vulkan` csúcson (`6ac323156`) másodszor is lefagyasztotta a B50-et (9 perc után `vk::DeviceLostError`, xe `Timedout job`, 2026-11-22 18:54); a javított csúcson (`049dac4e8`) hiba nélkül lefut (pp512 86 t/s, tg64 11,6 t/s). A lefagyás tehát a három javítással szűnt meg. Azt nem választottam szét, hogy melyik javítás (az Xe FA kernel a scratchen, az `xe2` split_k szűkítés N<=4-re, vagy az MLA split kikapcsolása) felel érte; a gyanú a lassú scratch + skalár shader MLA prefill út.
- A `vulkan-oom-alloc-failed` sem a B50-en, sem a 3090-en nem reprodukálható ballasttal (a sched reserve init-kor elkapja az OOM-ot). Kell hibainjektálásos teszt, vagy olyan eset, ahol a scratch a reserve után nő.

- `vulkan-fa-gqa-token-share`: a `q5_1` KV-nál lassulás (nb2 +23%). Kizárjuk a `q5_1`-et, vagy elfogadjuk és jelezzük a leírásban?
- `sched-input-staging`: egyik kártyán (B50, 3090 CUDA/Vulkan) sincs mérhető előny. Ejtsük, vagy várjunk a 6900 XT mérésre?