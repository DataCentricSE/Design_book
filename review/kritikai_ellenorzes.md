# Kritikai ellenőrzés – Process Design, Synthesis and Optimisation (EN + HU)

Ellenőrzött állapot: `main` @ `141c097` (2026-11-29). Ellenőrző: független kritikai szál, a `main` ágat nem módosította.

## 0. Összefoglaló

- **Terjedelem:** 93 feladat megoldással mindkét nyelven (a coordinator 102-t említett; a forrásban 93 `exercise` környezet van, EN és HU címkénként párban). Mind a 93 angol megoldást végigolvastam, a magyart számszerűen és szúrópróbaszerűen nyelvileg vetettem össze.
- **Számítások:** kb. 70 megoldás eredményét újraszámoltam független Python-szkripttel (LP/MILP, Bland-szimplex lépésről lépésre, korlátozás és szétválasztás csomópontszáma, Fenske/Underwood, TAC-képletek, CSTR-optimumok és ε-front, Lorenz, ODE-megoldók `nfev`, logisztikus illesztések, CCD standard hibák, t-kritikus értékek, adiabatikus ágyak, többszörös stacionárius állapotok stb.). **A számszerű eredmények túlnyomó többsége pontos.** Valódi számítási hibát nem találtam; a problémák **következetlenségek** (ugyanannak a mennyiségnek több helyen eltérő értéke), **pontatlan megfogalmazások** és **a modell és a kód közti eltérések**.
- **Önálló érthetőség (Alex kérése):** 89/93 megoldás a Modell → Számítás → Eredmény → Értelmezés szerkezetet követi; a modellek változókkal, mértékegységekkel, céllal, korlátokkal és behelyettesített számokkal szerepelnek (pl. minden `linprog`/`milp` feladatnál). Hiányosság: 4 megoldásban nincs külön *Eredmény* lépés (1. fejezet), és néhány helyen a modell nem egyezik a kóddal (lásd lent).
- **Hivatkozások:** statikus ellenőrzéssel nincs hiányzó `\ref`/`\cite` címke és nincs duplikált címke sem az EN, sem a HU változatban; a projektfájlok közti lefordított HU PDF-ben nincs „??”.
- **EN–HU egyezés:** mind a 93 feladat címkéje egyezik; a megoldásokban szereplő számok egyeznek (3 helyen a HU *Eredmény* sor rövidebb). Angol szövegmaradványt a HU fejezetekben nem találtam.
- **Eredeti anyagok (/mnt/project-files):** mindkét PDF a könyv korábbi/aktuális fordítása (EN „vol1”, 78 o.; HU, 209 o.), nem az eredeti diasor. A vol1 mind a 38 példája/feladata megvan a mostani EN változatban. **Az eredeti diasorok és MATLAB-kódok nincsenek a projektfájlok között**, így azok lefedettségét nem tudtam ellenőrizni.

### Legfontosabb 5 javítandó

1. **A BTX-kolonna „optimuma” több eltérő értékkel szerepel** (ch09 Simulator, valamint ch01, App B és ch13 BO): (37, 21, R = 1,557, Q = 1041 kW) vs. (38, 22) vs. (38, 21, R = 1,54, Q = 1036 kW); R/Rmin hol 1,05, hol 1,07. → Egy referencia-optimum kell.
2. **App B `exr:aspen-enum`:** a feladat rácsa N ∈ {20, 25, …, 60}, a megoldás mégis N = 37-et ad optimumnak, ami nincs a rácson.
3. **Fejezetszám ≠ fájl-/notebooknév:** a nyomtatott 9. fejezet a DoE, de a notebook `ch11_design_of_experiments.ipynb`; a hallgató a notebook-dobozban rossz számot lát.
4. **`ex:milp-reactor` / `exr:milp-pw`:** a „maximális hiba 6,26 és 4,60 €/h” rácsfüggő érték (u = 0,1-nél); a valódi szuprémum u → 0⁺ esetén a fix költség (7,5 és 5,5 €/h).
5. **Φ jelölésütközés:** Φ egyszerre a fedezet (margin) és a standard normális eloszlásfüggvény (Ch 12 BO `eq:bo-ei`, `exr:bo-ucb`; Ch 13 Sim `exr:sim-bo`).

Fejezetszámozás az alábbiakban a **fájlnév** szerint (ch09 = Simulator, ch10 = Reactor, ch11 = DoE, ch12 = MBDoE, ch13 = BO), mert a nyomtatott sorrend eltér.

---

## 1. Hibalista súlyosság szerint

Jelölés: **[M]** magas – a hallgató ellentmondást lát, vagy a megoldás hibás állítást tartalmaz; **[K]** közepes – pontatlanság, hiányos modell, jelölés; **[A]** alacsony – kerekítés, formázás. A sorszámok az EN fájlra vonatkoznak; a HU fájlban ±10 sorral eltolva ugyanott vannak, és ugyanígy javítandók, ha nincs külön jelezve.

### [M] Magas

| # | Fájl:sor | Hiba | Javaslat |
|---|---|---|---|
| M1 | `ch09_simulator_optimization.tex:189–196` | A módszertáblázat szerint a felsorolás optimuma (37, 21), a mintakeresésé (38, 22), mindkettő 459,0 k$/év; a szöveg „R = 1,54, azaz 1,05 Rmin”-t mond. | Egyetlen referencia: (37, 21), R = 1,557 = 1,07 Rmin (ezt adja `exr:sim-steam` számítása, és 1,557/1,459 = 1,067). A szövegben 1,05 → 1,07. |
| M1 | `ch09:236` (sorrendtábla) | A direkt sorrend 1. kolonnája (38, 21, R = 1,54, Q = 1036 kW), miközben ugyanez a kolonna egyedül optimalizálva (37, 21, R = 1,557, Q = 1041 kW). | Vagy ugyanazt a rácsot/eredményt használni, vagy egy mondatban megindokolni (más rács a szekvenciális számításban). |
| M1 | `ch09:342–343` (`exr:sim-shortcut`) | „N = 37, R = 1,56 … 2,7 Nmin és 1,07 Rmin” – ellentmond a 196. sor 1,05-ének. | M1 szerint egységesíteni. |
| M1 | `ch09:497–501` (`exr:sim-ps`) | „Négy indításból ugyanaz a terv”: (38, 22), 459,0 – de a felsorolás optimuma (37, 21). A hallgató nem tudja, melyik a valódi optimum. | Kiírni: (38, 22) és (37, 21) TAC-ja 0,1 k$/év-en belül azonos (lapos völgy); a referencia (37, 21). |
| M1 | `ch01_introduction.tex:1014` (`exr:intro-heuristics` c) | „optimális R = 1,05 Rmin” | → 1,07 Rmin (M1-gyel összhangban). |
| M1 | `ch13_bayesian_optimization.tex:527–528` (`exr:bo-btx`) | Referenciaként „a mintakeresés legjobb terve, (38, 22), 459,0” szerepel. | A felsorolás optimumára, (37, 21) 459,0 k$/év-re hivatkozni. |
| M2 | `appB_aspen.tex:271–289` (`exr:aspen-enum`) | A rács N ∈ {20, 25, …, 60} (81 pont – ellenőrizve), a megoldás szerint „a Python-modellel az optimum N = 37, NF = 21” – ez a rácson nincs rajta; ezzel a rácssal legfeljebb N = 35 vagy 40 jöhet ki. | „…a 13. fejezet finomabb rácsán (N = 16, 19, …) az optimum N = 37, NF = 21; ezen a durva rácson a legjobb pont N = 35 vagy 40.” (A pontos értéket a Python-modellel ki kell számolni.) |
| M2 | `appB_aspen.tex:317–318` (`exr:aspen-optuna`) | „A TPE kb. 70 szimuláció alatt éri el a felsorolás optimumát, szemben a rács 178-ával” – a ch09 táblázat szerint a TPE 64 szimulációval 459,2-t ér el, vagyis nem pontosan az optimumot; a 178 egy másik rács (ch09), nem az itteni 81 pontos. | Pontosítani: „64 szimuláció, 459,2 k$/év (0,05 %-on belül), a 178 pontos rács ellenében”. |
| M3 | `book/chapters/ch11_doe.tex:19`, `ch09…:16` stb. + `notebooks/` | A fájlok/notebookok neve a régi fejezetszámot viseli (ch11 = nyomtatott 9. fejezet, ch09 = nyomtatott 13. fejezet), és a `notebook` doboz a fájlnevet írja ki. A hallgató a „ch11” notebookot a 11. fejezetben keresi. | Notebookokat a nyomtatott sorrend szerint átnevezni (pl. `09_design_of_experiments.ipynb`), vagy a dobozban a fejezetszámot `\ref{ch:doe}`-vel írni ki, a fájlnév szám nélkül. A README táblázatát is igazítani. |
| M4 | `ch06_milp.tex` `ex:milp-reactor` (kb. 195. sor) és `exr:milp-pw` (436–437) | „A fix+változó közelítés maximális hibája 6,26 és 4,60 €/h” – ez az u = 0,1 rácspontban mért érték. Ha a reaktor létezik és u → 0⁺, a hiba a teljes fix költséghez (7,5 ill. 5,5 €/h) tart; u ≥ 0,5 esetén 4,57 ill. 3,36 €/h. | Vagy „u ≥ 0,1 kmol/h-ra 6,26 és 4,60”, vagy a szuprémumot megadni. A szakaszonként lineáris közelítés 1,55/1,13 értéke helyes. |

### [K] Közepes

| # | Fájl:sor | Hiba | Javaslat |
|---|---|---|---|
| K1 | `ch13_bayesian_optimization.tex:104–110, 284–294`; `ch09:521` | Φ egyszerre a fedezet (Φ(τ, T, r)) és a standard normális eloszlásfüggvény (EI képlet). `exr:bo-constr` már Φ_𝒩-t használ – következetlen. | Az eloszlásfüggvényre mindenhol Φ_𝒩 (vagy F_𝒩), a fedezet marad Φ. |
| K2 | `ch08_global.tex:533–541` (`exr:glob-fedN`) | A modell szerint w_j ≥ 0 és Σw_j = 1 (egyenlőség), a kód viszont `bounds=[(0.01, 1)]`-et és `w/w.sum()` normálást használ, egyenlőségi korlátozás nélkül. | A modellbe beírni: w_j ≥ 0,01, és a normálás miatt az egyenlőség a szimulációban teljesül. |
| K3 | `ch01_introduction.tex:893–894` (`exr:intro-decision`) | A `\solstep{Calculation}` kétszer szerepel egymás után (HU: `Számítás` 907. sor). | Az elsőt „Calculation” helyett beolvasztani a másodikba. |
| K3 | `ch01:902–903` | „d₁ marad a várható érték szerinti döntés, amíg P(s₃) kb. 0,75 alatt van” – ez a fejezetszöveg (0,5 : 0,3) arányú skálázására igaz (notebook), a feladat P = (0,2; 0,3; 0,5) arányával (2 : 3) a váltás 0,69-nál van. | „ha s₁ és s₂ valószínűsége 5 : 3 arányban oszlik meg, mint a fejezetben”. |
| K4 | `ch09:317–319` (`exr:sim-shortcut`) | D = F·z_B = 42,67-et használ, de a saját mérlegéből D = d_B + d_T = 42,62, és x_D,B = 0,99800 csak közelítőleg teljesül. A modell ezt nem mondja ki. | „Közelítésként D ≈ F z_LK” – vagy a két tisztasági előírásból pontosan kiszámolni D-t (a végeredmény Nmin = 13,8, Rmin = 1,46 nem változik). |
| K5 | `ch06_milp.tex:348–352` (`exr:milp-knapvalue`) | A feltételes feladatnak két optimuma van: a könyv {1,2,3,7,9,10,11,13} mellett {1,2,3,4,7,9,11} is 36 értékű, 19 kg. A „4. tárgy helyére élelem és bot” magyarázat csak az egyikre igaz. | Egy mondat: „az optimum nem egyértelmű; pl. …”. |
| K6 | `ch02_representation.tex:448` (`exr:repr-powers`) | „tr(Nᵏ)/k a k hosszú körök számát adja” – általánosan nem igaz (k = 6-ra 3/6 = 0,5, mert a zárt séták között ismételt rövidebb körök is vannak). | „…a legrövidebb kör hosszánál (itt k = 3) tr(Nᵏ)/k a körök száma”. |
| K7 | `ch03_flowsheeting.tex:398–406` (`exr:fs-heater`) | A modell „egyenlő hőkapacitásokat” feltételez, a S10 hőmérséklet-emelkedése (17,7 K) viszont az S03 eltérő cₚ-jével (2,7 vs. 3,890 kJ/kg K) jön ki; a behelyettesítés hiányzik. | Beírni: ΔT₁₀ = 26,3·(921·3,890)/(921·3,890 + 650·2,7) = 17,7 K. |
| K8 | `ch11_doe.tex:574` (`exr:doe-power`) | „A zaj háromszorozása nagyjából háromszorozza a szükséges kísérletszámot” – itt a centrumpontok száma nő 4-ről 12-re, a teljes kísérletszám 12-ről 20-ra; elméletileg a varianciával (×9) skálázódna. | „…itt a centrumpontok számát háromszorozta (4 → 12)”. |
| K9 | `ch01_introduction.tex:915–941, 1025–1037` | Az etanolos (`exr:intro-ethanol`) és a becslésköltséges (`exr:intro-estimates`) megoldásban nincs *Result* lépés; az EP₂ = 20,56 €/kmol csak a 2. szinten, szövegben jelenik meg. | `\solstep{Result}` hozzáadása (EP₂ = 20,56 €/kmol ≈ 0,47 €/kg etanol; ill. 90–180 k$, ±12 %). |
| K10 | `main_hu.tex:5` | A `\huchap` makró hiányzó fájl esetén csendben kihagyja a fejezetet – egy elírt vagy hiányzó HU fejezet hibaüzenet nélkül tűnne el. | Hiányzó fájlnál `\PackageWarning` vagy `\errmessage`. |
| K11 | `ch07_nlp.tex:437–438` (`exr:nlp-scaling`), `ch08:438` | A CSTR-modellre a később következő `sec:doe-case`-re hivatkozik (előre hivatkozás a nyomtatott sorrendben). A `glob-infeasible` modellje cₐ-t csak hivatkozással adja meg. | A `nlp-scaling` modellje teljes (rendben); a `glob-infeasible`-be is be lehet másolni a 3 mérlegegyenletet, vagy `sec:nlp-cstr`-re hivatkozni. |
| K12 | `ch13:313–320, 196, 485` | A kidolgozott példaszámítás hibás: „0,275/0,2781 = 98,7 %” – valójában 98,9 %. A 98,7 % a kerekítetlen mediánból (≈ 0,2745) jön. Ugyanígy UCB β = 2: 0,274/0,2781 = 98,5 (táblázat 98,6); `exr:bo-constr` 0,268/0,272 = 98,5 (szöveg 98,6). | A mediánt 4 tizedessel közölni (0,2745), vagy a százalékot a közölt értékből számolni. EN és HU egyaránt. |
| K13 | `notebooks/ch09_exercises.ipynb` (`exr:sim-steam`) | A dupla gőzáras teljes felsorolás cellája 10 percnél tovább fut (600 s-os korláttal megszakadt); a többi 22 notebook hibátlanul lefut. | Durvább rács, gyorsítótár vagy előre kiszámolt eredmény betöltése a hallgatói futtatáshoz. |

### [A] Alacsony

| # | Fájl:sor | Hiba | Javaslat |
|---|---|---|---|
| A1 | `appA_python.tex:161` | Buborékpont y = 0,75-nél 85,5 °C (könyv: 85,6). | 85,5 |
| A2 | `appA_python.tex:289, 295` | Euler Δt = 10: 68,125 → a két helyen 68,13 / „68.13”, a kód 68,12-t ír ki. | Elfogadható; esetleg 68,1. |
| A4 | `ch13:358–359` (`exr:bo-ninit`) | „1,3d és 5d között” – n₀ = 16 = 5,3d. | „1,3d és 5,3d között”. |
| A5 | `ch08:457–458` (`exr:glob-infeasible`) | 0,199 a 0,2001-nek 0,55 %-on belül, nem 0,5 %. | „kb. 0,5 %-on belül”. |
| A6 | `ch06_milp.tex:339, 534–536` (EN és HU is) | Sorvégi `\\\` (három backslash): `\\` + `\␣` – fölösleges vezérlő-szóköz. | `\\`-re javítani. |
| A7 | HU `appA_python.tex:196, 227`; HU `ch10:472` | A HU *Eredmény* sorokból kimaradtak a zárójeles számok (506/189, 42 434/519; 3,16 és 3,05 h, 1 − 0,375/0,543; 0,669 vs. 0,477). | Tartalmi hiba nincs; az EN-nel egyezően visszaírni. |
| A8 | `ch06_milp.tex:313` vs. ábra | A `exr:milp-order` csomópontszáma (7 vs. 9) ellenőrizve helyes, de csak „lefelé ágat előbb” mélységi bejárásra; ezt a megoldás nem mondja ki. | „mélységi keresés, először a ≤ ág”. |
| A9 | `ch05_duality.tex`, `ch10` | Az F betű a 10. fejezetben térfogatáram (m³/s), a 9./13. fejezetben móláris betáp (kmol/h). | Elfogadható, de a jelölésjegyzékben (HU `appC_glossary`) érdemes jelezni. |
| A10 | `ch06_milp.tex:486–488` (`exr:milp-pnsscale`) | A könyv analitikusan F = 110 t váltási pontot ad (helyes), a notebook rácsos kiírása „111.0 t”. | A notebookban a váltást analitikusan vagy finomabb ráccsal kiírni, hogy a két szám egyezzen. |

---

## 2. Fejezetenkénti állapot és ellenőrzött eredmények

✓ = újraszámolva és egyezik; ~ = elvben ellenőrizve (képlet, nagyságrend), sztochasztikus vagy Aspen-függő, nem futtattam újra; ✗ = lásd hibalista.

**App A – Python:** dew/bubble (✓, A1), LSODA `nfev` 506/189/380/1744 és 42 434/519 (✓ pontosan), CSTR τ* = 3,162 h, 0,375 vs. 0,543 (✓), flash V/F = 0,431 (✓), Euler (✓, A2), Lorenz 10⁻⁶ / 5·10⁻⁵ / 0,23 / 14 (✓).

**App B – Aspen:** scan (~), enum (✗ M2, a 81 pont ✓), Optuna (✗ M2), cache (~; kód logikailag helyes).

**Ch 1 – Intro:** decision (✓ számok, ✗ K3), ethanol EP₂ = 20,56 €/kmol (✓, K9), well-defined (szöveges, rendben), heuristics (✓ 41/30/35 m³, ✗ M1), estimates (✓ 90–180 k$, 3–6 %, ±12 %; K9).

**Ch 2 – Representation:** purge (✓ 535,7/428,6/107,1/385,7/42,9 kg/h, mátrixok), powers (✓, K6), sequences (✓ 5 sorrend, 10 kolonna, S₇ = 132), HDA (✓ körök, szakítóhalmazok, sorrend), partition (✓), count (✓ 2⁸, 2¹², 2³³, 2¹³⁵ ≈ 4·10⁴⁰, 2¹⁰²⁰ ≈ 10³⁰⁷, 10 levél).

**Ch 3 – Flowsheeting:** gain (✓ 2054,3 kg/h, 35 iteráció, 1/|ln a| skálázás), tear (✓ 2302,6, 16/15 iteráció), EO (✓ S04 = (323,7; 181,6; 47,4), S10 = (604,5; 497,6; 469,0), kond. = 7,6), heater (✓ 26,3 K, 49,8 kW, 17,7 K; K7), Wegstein (✓ 552,6).

**Ch 4 – LP:** range (✓ 0 ≤ c₁ ≤ 4, csúcsváltások 4-nél és 12-nél), standard form (✓ réstagok 400/0/200/0), Bland (✓ saját tört-aritmetikás szimplexszel: Dantzig x₃,x₅,x₁ – 150/210/230; Bland x₁,x₂,x₃,x₅,x₁ – 100/125/175/190/230), mixB (✓ teljes táblázat és árnyékárak), blend (✓ 0,775 €/l, 0,025), ops (✓ 16,24 k€, 1,12/1,47), cells (✓ 34 800 €, időtartományok), raw blend (✓ 1950 €, 9650 €), small tableau (✓ Q = 2,5).

**Ch 5 – Duality:** dual of dual (✓ 6250), equality (✓ y_land = 32,5 / −5), CS és érvényességi tartomány 80–400 ha (✓), rent (✓ y = 500/600/400/750, újraoldva egyezik), mixB árnyékár és redukált költségek 0/120/550/50/510 (✓).

**Ch 6 – MILP:** branching order 7 vs. 9 csomópont (✓, A8), knapsack értékekkel 41 és 36 (✓, K5), scale 2,09 és 16 kmol/h (✓), piecewise (✓ szakaszok, 86,92/87,50/87,53, 125,48/127,50/125,68; ✗ M4), PNS scale 610/810/1604/1830, 110 t (✓), make-or-buy 8,57 t/h, 37/211 €/h, MILP 459/600 €/h (✓ milp-vel).

**Ch 7 – NLP:** one active (✓ x* = (1,1654; 1,3581), μ = 0,716), sensitivities (✓ −0,0604, −0,1748), golden (✓ 26/41), scaling (✓ optimum Φ = 0,2781 a (13,1 min; 340,2 K; 1,23) pontban; a 8 indítás eredménye ~), extrapolation (✓ K = 200 ± 6, 186 ± 4, ≈ 25 σ), Lagrange (✓), advertising (✓ 2,464/2,607, μ = 0,25, 15,02), stationary points (✓), line search (✓ 28 vs. 22), world (✓ 1,59 %/év, 13,0 / 9,44 mrd, K = 11,6 ± 0,5 és 11,4 ± 0,1).

**Ch 8 – Global:** Rosenbrock és PSO-paraméterek (~, sztochasztikus), infeasible start (✓ S_C = 0,22 a kezdőpontban, referencia 0,2001; A5), Pareto ε-front (✓ mind a 6 sor SLSQP-vel: 0,274/0,251/0,214/0,183/0,129 és a helyek), fed-batch (~, K2).

**Ch 9 – Simulator:** shortcut (✓ Nmin = 13,8, θ = 3,213, Rmin = 1,46; K4), steam (✓ TAC-felbontás 341,6 + 9,4 + 257,8, 256,0 k$/év, 459,0; ✗ M1), purity (✓ arányok 3,4/3,9 %, 13 %), four-component (✓ 5 sorrend, hűtési igények; etilén Tc ≈ 9 °C helyes), pattern search (✗ M1), surrogate BO (✓ arányok 14 % → 5 %; ~ a szimulációs értékek).

**Ch 10 – Reactor:** noise (~, 500 adatsor), single temperature (✓ logika: T = T_ref-nél a két E-oszlop nulla), yield CSTR/PFR (✓ 22,4 min/0,477, 20,1 min/0,669 és mind a 4 arány), cascade (✓ 64,9 és 3,0 k€), MSS (✓ 0,136 < τ < 74,1 min, 300/400/498,6 K), beds (✓ 0,476/0,705/0,802, 695,1/645,9/619,5 K, 0,488), order–volume (✓ teljes táblázat), optimal X (✓ 0,909, 550 m³, 60 500 USD/h, 0,876/0,941), parallel (✓ táblázat).

**Ch 11 – DoE:** yield response (✓ 0,468 a (20; 334; 1,5) pontban, 0,817 a sarokban; t-érték indoklása helyes), face-centred (✓ SE táblázat 0,41/0,27/0,26/0,35 és 0,34/0,32/0,60/0,35), power (✓ t-kritikus értékek, jel/zaj 2,9/3,9; K8), steepest ascent (✓ lépésvektor, kezdő fedezet 0,162, 34 kísérlet), alias (✓ felbontás IV).

**Ch 12 – MBDoE:** A/E (✓ D-hatásfok 0,92/0,86), T_ref (✓ −4,661 és −8,157; az E-k SE-je nem változhat – helyes érvelés), c_C only, gap (✓ 0,63), seq2, discrimination (~, a notebook eredményei; a logika rendben).

**Ch 13 – BO:** UCB, n₀, constraint (✓ a korlátos referencia-optimum 0,2718 a (14,4; 334,9; 1,28) pontban; ✗ K12, A4), multi-objective, BO vs. RSM (✓ térfogatarány 32), BTX integer (✓ |C| = 1353; ✗ M1).

---

## 3. Önálló érthetőség és modellfelírás (Alex kérése)

- A megoldások **jól megfelelnek** a kérésnek: a lineáris és vegyes egészértékű modellek (Ch 4–6) változóval, mértékegységgel, célfüggvénnyel, minden korláttal és a konkrét számokkal szerepelnek, és a kód ugyanazt a modellt oldja meg. Példaértékű: `exr:lp-range`, `exr:lp-cells`, `exr:dual-rent`, `exr:milp-makebuy`.
- Ahol a modell nem önálló vagy eltér a kódtól: K2 (fed-batch), K4 (shortcut D), K7 (heater S10), K11 (CSTR-modell csak hivatkozással), M2 (Aspen-rács).
- Sztochasztikus feladatoknál (GA/PSO/BO/MBDoE) a számok csak a notebook adott magjával reprodukálhatók; javaslom minden ilyen megoldásban a mag (`seed`) és a futtatások számának egyértelmű megadását (a legtöbbnél megvan).

## 4. EN–HU egyezés

- 93/93 feladat, azonos címkék és sorrend; a `main_hu.tex` ugyanazokat a fejezeteket ugyanabban a sorrendben tölti be, plusz a HU szójegyzéket (`appC_glossary`).
- A megoldásokban a számok egyeznek (automatikus összevetés tizedesvessző-normálással); eltérés csak A7.
- A szúrópróbák (pl. `exr:lp-range`, `exr:reac-parallel`, ch09 táblázatok) alapján a magyar szöveg szakszerű, a terminológia következetes.

## 5. Eredeti anyagok

- `/mnt/project-files/design_book/Process_Design_and_Synthesis_vol1.pdf`: a könyv korábbi, 5 fejezetes EN fordítása. Mind a 38 példa és feladat címe megtalálható a mostani forrásban.
- `/mnt/project-files/hu/Folyamattervezes_HU.pdf`: a mostani HU változat fordítása (2026. 11. 29.), „??” nélkül.
- **Az eredeti diasorok és MATLAB-kódok nincsenek a projektfájlokban**, ezért ezek példáinak lefedettségét nem tudtam ellenőrizni. Ha Alex feltölti őket (vagy megadja a OneDrive-mappát), ez a pont pótolható.

## 6. Amit nem ellenőriztem

- Aspen Plus-függő eredmények (App B) és a sztochasztikus benchmarkok pontos számai (Ch 8 GA/PSO, Ch 13 BO-ismétlések, Ch 12 tervkereső) – ezeket nem futtattam újra egyenként; a notebookok futtathatóságát lásd a 7. pontban.
- LaTeX-fordítás: a konténerben nincs TeX; a hivatkozásokat statikusan és a lefordított HU PDF-en ellenőriztem.

## 7. Notebookok futtathatósága

Lásd a `review/notebook_futtatas.txt` fájlt (mind a 23 notebook `nbconvert --execute`-tal, 600 s cellánkénti időkorláttal).
