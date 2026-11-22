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
| 🟡 | `cuda-set-rows-warp` | kvantált `SET_ROWS`, 1 warp/blokk | tesztelt (`SET_ROWS` 191/191), külön számot nem rögzítettem | Ágankénti A/B szám hiányzik: `llama-bench` q4_0/q8_0/iq4_nl KV-val (prefill, tg) az ág vs. `origin/master`, 3090-en; vagy `test-backend-ops perf -o SET_ROWS`. HIP-en elég a teszt. Ha nincs mérhető nyereség, a leírás nem állíthat gyorsulást. |
| 🟡 | `cuda-mmvq-rows` | MMVQ 4 sor/blokk `iq3_s`, `iq3_xxs`, `iq2_s` és `q3_K` típusokra; `iq3` rácsok shared memóriában | tesztelt, külön számot nem rögzítettem | Ágankénti A/B hiányzik: `test-backend-ops perf -o MUL_MAT` (n=1) `iq3_s`/`iq3_xxs`/`iq2_s`/`q3_K`-ra és egy ilyen súlyú modell tg-je, 3090-en az ág vs. `origin/master`. A 4 soros út a GENERIC táblára kapuzott; ellenőrizni, hogy a többi arch (Turing, GCN, RDNA1) változatlan. |
| 🟢 | `cuda-fa-iq4nl` | FA `iq4_nl` KV cache-hez | lásd fent | — |
| 🟢 | `cuda-fa-gqa-vec` (az `iq4nl`-re épül) | FA vektor kernel több Q fejet dolgoz fel egy K/V fejhez, blokkonként; decode és MTP verify | 3090, `q8_0`/`q4_0` 14B, tg128@16k: +24/+27%; pp2@16k: +28/+34% | — |
| 🟢 | `cuda-fa-mma-quant` (az előző kettőre épül) | FA MMA kernel közvetlenül kvantált K/V-t olvas; decode és MTP verify | 9B tg@16k: +4…+5%; 27B `q8_0`: +7,9% | — |
| 🟢 | `hip-mmq-q4k-q5k` | RDNA2 és GCN dp4a MMQ `q4_K`/`q5_K`-hoz, előkombinált sub-block scale-lel | 6900 XT prefill: +0,3…+3,7% | — |
| 🟢 | `hip-mmq-rdna2-j128` (az előzőre épül) | J128 MMQ tile-ok `q4_K`/`q5_K`-hoz RDNA2-n | ugyanez | — |
| 🟢 | `hip-mmvq-rdna2-warps` | RDNA2 mat-vec 4 warppal `iq4_nl`, `iq4_xs`, `q4_K`, `q5_K`-hoz egy oszlopnál | tg: +1…+4% | — |
| 🟡 | `hip-q23k-hipblas` | RDNA2 dekvantálás + hipBLAS `q2_K`/`q3_K`-hoz nagy batchnél | tesztelt | A/B hiányzik a 6900 XT-n: `q2_K`/`q3_K` prefill (pp512, pp2048) az ág vs. `origin/master`, és a hipBLAS-ra váltás batch-küszöbének igazolása. Más RDNA2-kártyán (6700/6800) a küszöb nem igazolt. |
| 🟡 | `sched-input-staging` | graph inputok staged pufferen át, a backend pinned host bufferében | a B50-en zajon belül; csak részleges offloadnál számít | Nincs bizonyított előny: a B50-en részleges offloadnál (`-ngl 24`) zajon belül. Kell egy eset, ahol számít (3090 vagy 6900 XT eGPU, részleges offload, alap vs. `GGML_SCHED_SYNC_INPUTS=1`). Közös scheduler-kód, ezért a `test-backend-sched` és CUDA/HIP ellenőrzés is kell. Ha nincs mérhető előny, ne menjen fel. |

A HIP-es 9B `q4_0` tg@16k 51,5 → 61,9 t/s (+20%) javulás valószínűleg nem a `hip-*` ágaktól jön, hanem a HIP-en is érvényes CUDA FA ágaktól (`cuda-fa-gqa-vec`, `cuda-fa-mma-quant`); ágankénti bontást nem mértem.

### Vulkan, általános és robusztusság

| Állapot | Ág | Tartalom | Mért hatás | Megjegyzés (mi van hátra) |
|:-:|---|---|---|---|
| 🟢 | `vulkan-intel-anv-vram-budget` | diszkrét Intel GPU-k szabad VRAM-jának jelentése Mesa ANV-vel | lásd fent | — |
| 🟡 | `vulkan-small-bar-vidmem` | host-visible VRAM csak akkor, ha a BAR a VRAM legalább felét lefedi (B50: BAR 256 MB) | B50: nincs mérhető hatás, szűk VRAM mellett sem. 27B IQ4_XS ub256 d32768: pp256 134,2 → 134,5, tg32 6,63 → 6,63 t/s (q8_0: pp256 136,6 → 137,3, tg32 6,42 → 6,42); 1200 és 1500 MiB VRAM-ballasttal d4096-nál pp256 265,5/266,8 vs 265,2/264,9, tg32 9,31/9,34 vs 9,30/9,32 (alapértelmezett vs. `GGML_VK_ALLOW_SMALL_BAR_VIDMEM=1`) | Gyorsulást nem lehet állítani: a B50-en a régi és az új út egyformán gyors. Csak robusztussági javításként érvelhető (a driver az ablakon túl rendszermemóriába teszi a host-visible allokációt, ez eGPU-n, Thunderboltnál lehet katasztrofális); ehhez Thunderbolt-os kártyán kell egy eset, ahol a régi út lassabb. Ha nincs ilyen, ne menjen fel. |
| 🟡 | `vulkan-oom-alloc-failed` | `GGML_STATUS_ALLOC_FAILED` OOM-nál graph compute közben, a processz kilövése helyett | B50-en nem reprodukálható (lásd Megjegyzés); az `-ngl 99` 27B IQ4_XS futások mind lefutottak | A B50-en (Mesa ANV, xe meghajtó) nem sikerült OOM-ot előidézni: 1900–2500 MiB VRAM-ballaszttal (a szabad VRAM 15793 → ~13300 MiB, kisebb a modellnél) a 27B IQ4_XS q8_0 d8192 pp2048 a base-en és az ágon is hiba nélkül lefutott (rc=0), valószínűleg azért, mert a meghajtó a VRAM-ot rendszermemóriába szorítja ki ahelyett, hogy az allokációt elutasítaná (ezt nem ellenőriztem külön) (egyetlen ágfutás, 2100 MiB-nál, pp2048 237 helyett 130 t/s lett; a másik három méretnél nincs ilyen, ezért szórás is lehet, a kiszorítást nem bizonyítja). Az ág viselkedése ezért a B50-en nem ellenőrizhető. Teendő: olyan kártyán kipróbálni, amely szigorúan elutasítja az allokációt (NVIDIA vagy AMD, tele VRAM, `llama_decode` -2-t kell adjon, a kontextus használható marad), vagy a hibát egy `vk::OutOfDeviceMemoryError`-t dobó teszttel előidézni. |
| 🟡 | `vulkan-host-upload` | CPU-másolat kis async inputokra, staged DMA nem-pinned súlyokra | B50: 14B `-ngl 24` pp512 199,2 → 201,2 (+1%), tg64 4,90 → 4,98 (+2%); `-ngl 99` ±0% | A B50-en nem mérhető: ReBAR nélkül a host-visible VRAM ablak 256 MB, ezért a CPU-másolat és a staged DMA ág itt nem lép életbe (csak host-coherent/ReBAR memóriánál, illetve host-visible device-local célnál aktív); a +1…+2% zajszintű. Kell egy kártya ReBAR-ral vagy multi-device AMD-vel (6900 XT, 3090 eGPU), részleges offload és nem-pinned súlyok mellett. A leírásban jelezni, hogy a hatás ReBAR-függő. |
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
| 🟢 | `vulkan-fa-dequant-transpose-types` | dequant+transpose f16 scratch `q4_0`, `q4_1`, `q5_0`, `q5_1` és `iq4_nl` FA-hoz | B50, ágon külön: 14B pp512 @d16384 `q4_0` +32%, `iq4_nl` +63%; 9B pp512 @d8192 `q4_0` +12%, `iq4_nl` +34%, `q8_0` ±0; pp2/pp8/tg ±0. 6900 XT: +30…+58% prefill 16k mélységnél `iq4_nl`-lel (összevont ágon) | — |
| 🟢 | `vulkan-fa-scratch-kv-chunks` | FA f16 KV scratch a szabad VRAM-on belül, KV-chunkokban, ha nem fér el; a chunk-kód külön pipeline-ban (512-es flag) | 27B + draft, 128k ctx: pp 77 → 451 t/s | — |
| 🟢 | `vulkan-fa-mask-barrier` | skalár FA egy workgroup subgroup-jait szinkronban tartja mind-nulla maszkú blokkoknál; csak AMD-n aktív (256-os flag) | RX 6900 XT f16: 77 → 24 ms | — |
| 🟢 | `vulkan-fa-f16-scratch-large-heads` | MLA prefill kvantált KV cache-sel az f16 scratch-en, coopmat2-n is; az Intel Xe FA kernel is olvassa a scratchet | B50, ágon külön: hsk576 prefill (nb512, kv8192) q8_0 398 → 49 ms (8×); GLM pp512 @d8192 q8_0 19,0 → 170,0 t/s; 9B pp512 @d8192 q8_0 501 → 781 (+56%). `iq4_nl`/`q4_x`-nél a `dequant-transpose-types` is kell (önmagában az ág nem hoz: GLM `iq4_nl` 9,0 → 9,0), együtt: GLM `iq4_nl` 9,0 → 170,1 t/s, 9B `iq4_nl` 374 → 773. RTX 3090 coopmat2: 111 → 28,2 ms (korábbi mérés) | A `q4_x`/`iq4_nl` előnyhöz a `vulkan-fa-dequant-transpose-types`-nak előbb be kell menni (a PR-sorrendben így van). `FLASH_ATTN_EXT` 5738/5738 a B50-en; a 3090 coopmat2 útját az Xe-módosítás nem érinti. |
| 🟡 | `vulkan-fa-gqa-token-share` | K/V olvasás megosztása a verify tokenek közt a skalár FA GQA úton | B50: nincs hatás (mikro: hd256/hd576 nb1–3 ±1…3%, kivétel iq4_nl nb1 −13%; 9B pp2/pp8 @d8192 ±1…2%) | A B50 coopmat1 utat használ, ezért az ág skalár útja itt nem fut. Mérés kell azon a kártyán, ahol a skalár FA fut (6900 XT, esetleg 3090 Vulkan): verify-alakok (`llama-bench -p 2,4,8 -d 16384`) az ág vs. `origin/master`. |
| 🟡 | `vulkan-fa-cm1-token-share` (a `gqa-token-share`-re épül) | coopmat1 FA megosztja a K/V olvasást a verify tokenek közt Intel Xe2-n és NVIDIA-n | B50: nincs hatás (9B q4_0/q8_0/iq4_nl pp2/pp8 @d8192 −2…0%; mikro nb1–3 ±1…3%, MLA q8_0 prefill −11…−15%) | A B50-en (Xe2) nem hoz mérhető nyereséget a 9B modellen, az összevont ágon sem (9B q4_0 pp8 119,7 t/s ≈ az `xe2-fa-decode` önmagában mért 118,9). Kell NVIDIA-mérés (coopmat1-útvonal, 3090 Vulkan): pp2/pp8 mély kontextusnál az ág vs. `origin/master`. Ha nincs ott sem nyereség, el kell dobni. A `gqa-token-share`-rel együtt mérendő. |
| 🟢 | `vulkan-intel-xe2-fa-decode` | Intel Xe2 decode/verify FA a skalár shaderen q4_0/q4_1/q5_1 K-ra, hosszabb split_k (csak n_rows<=4) | B50, ágon külön, 9B @d8192: q4_0 pp2 +13%, pp8 +28%, tg +8%; q8_0 +14%/+32%/+8%; iq4_nl +17%/+36%/+8%; pp512 és f16 ±0. Mikro (kv 20736, 1/2/3 token): q8_0 1717/3107/6079 → 850/1550/2140 µs, q4_1 1306/2570/4976 → 624/1035/1490, q5_1 1413/2769/5753 → 649/1173/1829, q4_0 1569/2732/5224 → 732/1210/1740, iq4_nl 2025/3442/6737 → 760/1398/2225. MLA prefill nem lassul (q8_0 396 vs 398 ms, iq4_nl 745 vs 731 ms). 14B (hd128) ±0: ezt az ág nem érinti | — |
| 🟡 | `vulkan-fa-nvidia-hd256-decode` | NVIDIA hd256 decode FA a skalár shaderen, n_rows-os tile-okkal | — | Ágankénti A/B hiányzik: hd256-os modell (Qwen3.5/3.8) tg mély kontextusnál a 3090-en (Vulkan) az ág vs. `origin/master`. |
| 🔴 | `vulkan-fa-pascal-split` | FA decode split alakonként NVIDIA Pascalon | nem tesztelhető | Pascal-kártya kell (nincs); addig csak build. Teendő: Pascalon `FLASH_ATTN_EXT` teszt és decode-perf, különben ne menjen fel. |
| 🟡 | `vulkan-fa-rdna2-tiles` | RDNA2 f16 hd256 prefill és hd256 decode tile-ok a skalár FA-hoz; FA prefill tile AMD RDNA2-re | — | Ágankénti A/B hiányzik a 6900 XT-n: f16 hd256 prefill és decode az ág vs. `origin/master`. Más RDNA2-kártyán és más generáción a tile-választás nem igazolt. |
| 🟡 | `vulkan-fa-coopmat2-hd512-tiles` | 16 oszlopos, 128 szálas coopmat2 FA tile MLA decode-hoz; 16 key oszlop blokkonként hd512/576-hoz | — | Kell hd512/576-os (MLA) mérés coopmat2-n (3090) az ág vs. `origin/master`, legalább `test-backend-ops perf -o FLASH_ATTN_EXT` hd512/576-ra. A B50 nem coopmat2-képes, ott nem mérhető. A `mla-decode-head-groups` B50-es eredménye miatt MLA-nál az új base-hez képest is kell A/B. |
| 🟠 | `vulkan-mla-decode-head-groups` | MLA decode több fejjel, mint egy sorblokk: K/V-t fejcsoportonként egyszer olvassa; csak `GGML_VK_FA_MLA_SPLIT=1`-gyel kapcsol be | B50, hsk576 decode, kv32768, nb1: f16 2,4 → 14,4 ms (6× lassabb), q8_0 2,8 → 5,8 ms, iq4_nl 4,0 → 11,7 ms (`GGML_VK_FA_MLA_SPLIT=1` vs. 0, új base); GLM q8_0 tg64 @d16384 önmagában 6,11 → 4,59 t/s. Az ág eredeti számai (f16 3051 → 1297 µs) régebbi base-en készültek | **Alapból ki van kapcsolva, a B50-en nyereséget nem hoz.** Az Intel Xe FA kernel nem veszi át a virtuális fejeket, ezért ott lassabb. Teendő: 3090-en és 6900 XT-n mérni (hsk576 decode, `test-backend-ops perf`); ha ott sincs nyereség, az ág ne menjen fel. Az Intel kvantált MLA decode-ot az `xe2-fa-decode` már gyorsítja. |

Az Intel-ágak együtt (az új `-vulkan` csúcs vs. `origin/master`, B50, 2026-11-22): 9B @d8192 pp2 +15…17%, pp8 +28…35%, tg +9%, pp512 `q4_0` +73%, `q8_0` +55%, `iq4_nl` +107% (f16 ±0). 14B @d16384 pp512 `q4_0` 64,2 → 204 t/s (+218%), `q8_0` 85,2 → 207 (+143%), `iq4_nl` 52,3 → 206 (+294%); a 14B pp2/pp8/tg viszont −1…−3% (egy futás, `-r 1`; az `xe2-fa-decode` önmagában ±0, tehát zaj vagy egy másik ág okozza, ez nincs szétválasztva). A decode/verify nyereség az `xe2-fa-decode`-tól jön, a kvantált KV prefill nyeresége a `dequant-transpose-types` és az `fa-f16-scratch-large-heads` együttesétől (Xe FA kernel a scratchen); a `gqa-token-share` és a `cm1-token-share` a B50-en semleges, a `mla-decode-head-groups` pedig ott nem hoz semmit. GLM q8_0 @d16384 (összevont ág): pp512 86,0 t/s, tg64 11,6 t/s (a base tg64-e 6,11 t/s); `iq4_nl` pp512 86,5, tg64 8,2 t/s.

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
- A mask-barrier AMD-re kapuzása után az NVIDIA már nem kapja meg a barriert, ezt a 3090-en még nem mértem újra (f16 prefill valódi causal maskkal, hd256).
- Az RX 6900 XT-t a kapuzás után nem mértem újra (az AMD-út konstrukció szerint változatlan).
- `vulkan-mla-decode-head-groups`: maradjon-e egyáltalán, ha a 3090/6900 XT mérés sem mutat nyereséget (a B50-en nem hoz semmit, alapból ki van kapcsolva)? A coopmat2 (3090) és az AMD hatása ismeretlen.
- A GLM q8_0 d16384 prefill (`-p 512 -n 0 -d 16384`) a javítások előtti `-vulkan` csúcson (`6ac323156`) másodszor is lefagyasztotta a B50-et (9 perc után `vk::DeviceLostError`, xe `Timedout job`, 2026-11-22 18:54); a javított csúcson (`049dac4e8`) hiba nélkül lefut (pp512 86 t/s, tg64 11,6 t/s). A lefagyás tehát a három javítással szűnt meg. Azt nem választottam szét, hogy melyik javítás (az Xe FA kernel a scratchen, az `xe2` split_k szűkítés N<=4-re, vagy az MLA split kikapcsolása) felel érte; a gyanú a lassú scratch + skalár shader MLA prefill út.
- A `vulkan-oom-alloc-failed` a B50-en nem reprodukálható (valószínűleg a meghajtó kiszorít a rendszermemóriába, és nem utasítja el az allokációt), tehát az ág hatását NVIDIA/AMD kártyán kell megnézni.
