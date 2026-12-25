# GEMINI.md — Real-Time Portfolio Risk Landscape (`risk-viz`)

## 1. Projektziel & Lernfokus

`risk-viz` ist eine hochperformante, interaktive 3D-Visualisierung von Options- und Derivate-Risikolandschaften (z. B. Spot vs. Volatilität, Spot vs. Zeit) in Echtzeit (Ziel: **60 FPS**).

- **Anwendungsfall:** Stilisiertes Emittenten-Portfolio (z. B. delta- und vega-neutral gehedgte Barrier-, Digital- und Reverse-Convertible-Strukturen) auf **Einzelaktien und Indizes** (strikt **1D Single-Underlying**, keine Baskets / keine Multi-Asset-Korrelation). Ziel ist es, Drift aus der Neutralität, Pin-Risk, Ex-Dividenden-Sprünge und Barriere-Klippen visuell und numerisch begreifbar zu machen.
- **Lern- und Qualitätsfokus:**
  - Tiefe in Quant-Mathematik (höhere & Cross-Greeks: Delta, Gamma, Vega, Vanna, Volga, Charm, Theta; zeitabhängige Zinskurven; diskrete Cashdividenden; Dupire Local Volatility; 1D-PDE-Methoden).
  - Hardware-nahe Performance-Optimierung (Structure-of-Arrays, Cache-Lokalität, Zero-Allocation Hot Paths, `rayon`, später ggf. SIMD via `wide` oder WGSL Compute Shader).
  - **Sauberes, idiomatisches Rust.**

---

## 2. Architektur & Workspace-Struktur

Strikte Trennung zwischen Domänen-/Rechenlogik und Darstellung über einen Rust-Workspace:

```text
crates/
├── risk-core/   # Pure Library: Domänentypen, Marktdaten, Pricer, PDE, Dupire, Gitter-Evaluation
└── risk-viz/    # Binary: Schlankes eframe/egui + wgpu 3D-Frontend
```

### Entkopplungsvertrag
- **`crates/risk-core`** hat **keinerlei** Abhängigkeiten zu `wgpu`, `egui`, `eframe`, Fenster-Systemen oder Grafik-Crates. Kein I/O, kein Logging und keine unnötigen Heap-Allokationen im Hot Path.
- **`crates/risk-viz`** enthält **keine** Finanzmathematik. Es übergibt Markt-/Szenarioparameter an `risk-core` und konsumiert ausschließlich ein flaches, rendering-freundliches Resultat (z. B. ein `RiskSurface`-Struct mit Dimensionen, Achsen-Ticks und `Vec<f32>`-Höhenfeld / Metriken).

---

## 3. Quant- & Modellierungs-Spezifikation

### 3.1 Scope: 1D Single-Underlying
- Alle Portfolios und Risikolandschaften beziehen sich auf genau ein Basiswert-Asset (Einzelaktie oder Equity-Index).
- Keine Multi-Asset-/Basket-Payoffs, keine Korrelationsmatrizen, keine mehrdimensionalen PDEs.
- Der 1D-Zustandsraum in $S$ ist bewusst gewählt, damit 1D-Finite-Differenzen-PDEs im Sub-Millisekunden- bis niedrigen Millisekunden-Bereich lösbar sind und Echtzeit-Interaktion erlauben.

### 3.2 Marktdaten & Term Structures
1. **Zeitabhängiger Zins (Yield / Discount Curve):**
   - Keine fixe skalare Zinskonstante im Datenmodell, sondern eine deterministische Zins-/Diskontkurve $P(0, t) = \exp\left(-\int_0^t r(u)\,du\right)$ (z. B. stückweise konstante Forward-Rates $r(t)$ oder log-lineare Diskontfaktor-Interpolation).
   - Optional ergänzbar durch eine kontinuierliche Repo-/Borrow- bzw. Index-Dividendenrendite-Kurve $q(t)$.
   - Für analytische Formeln (Maturity $T$): effektive Zero-Rate $\bar{r}(T) = -\frac{1}{T}\ln P(0, T)$; für PDEs: momentane Forward-Rate $r(t)$ und $q(t)$ pro Zeitschritt.

2. **Diskrete Cashdividenden:**
   - Geordneter Schedule $\{(t_i, D_i)\}$ mit $t_1 < t_2 < \dots < t_m$ und $D_i \ge 0$.
   - **Exakte Behandlung (1D-PDE):** Rückwärts-Sprungbedingung am Ex-Dividenden-Datum $t_i$:
     $$V(S, t_i^-) = V(S - D_i, t_i^+)$$
     via Interpolation über das Spot-Gitter. Für kleine Spots nahe $D_i$ muss explizit eine Konvention gegen negative Kurse definiert und dokumentiert werden (z. B. Floored-Cash $\max(S - D_i, 0)$ oder hybride/proportionale Glättung im linken Tail).
   - **Analytische Baseline (MVP / Validierung):** Escrowed-Dividend- oder Forward-Adjustments klar als Approximation kennzeichnen; für Barriere-Optionen und Dupire Local Vol ist die PDE-Sprungbedingung maßgeblich.

3. **Dupire Local Volatility $\sigma_{\text{loc}}(S, t)$:**
   - **Kalibrierung aus Implied-Vol-Fläche:** Parameterisierte, arbitragefreie Implied-Volatilitätsfläche $\sigma_{\text{imp}}(K, T)$ bzw. Total Variance $w(y, T) = \sigma_{\text{imp}}^2(K, T)\,T$ (z. B. SVI / SSVI) mit Ableitung von $\sigma_{\text{loc}}^2(S, t)$ über die Dupire-Gleichung in Total Variance (numerisch deutlich stabiler als direkte Call-Preis-Ableitungen).
   - **Konsistenz mit Zinskurve & diskreten Dividenden:** Forward- und Pure-Spot-/Escrowed-Behandlung sauber und konsistent zwischen Implied-Vol-Fläche, Dupire-Formel und PDE halten.
   - **No-Arbitrage-Invarianten:** Explizite Prüfung auf Kalender-Arbitrage ($\partial_T w \ge 0$) und Butterfly-Arbitrage (positiver Dupire-Nenner); regulierte/geclampte Grenzfälle nur transparent und mit Diagnose-Metadaten, niemals stillschweigend fehlerhaft.
   - **Interaktiver Modus:** Zusätzlich zur Kalibrierung aus Markt-IVs sind direkte Skew-/Smile-/Level-Shifts für Live-Slider in `risk-viz` vorzusehen.

### 3.3 Pricing-Engines
1. **Analytischer Pricer (Baseline & Referenz):**
   - Black-Scholes (Vanilla, Digital) im **Structure-of-Arrays (SoA)**-Layout für Cache-Lokalität und spätere SIMD-Vektorisierung.
   - Analytische Greeks: PV, Delta, Gamma, Vega, Vanna, Volga, Charm, Theta.
   - Dient als MVP, als schneller Vergleichs-Pricer und als exakter Konvergenz-Testfall für die PDE-Engine (im Flat-Vol-, Zero-Dividend-Limit).

2. **1D Finite-Differenzen PDE-Engine (Unified Engine für Exotics, Dividenden & Local Vol):**
   - Löst die 1D-Black-Scholes-Dupire-Rückwärts-PDE:
     $$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma_{\text{loc}}^2(S, t) S^2 \frac{\partial^2 V}{\partial S^2} + (r(t) - q(t)) S \frac{\partial V}{\partial S} - r(t) V = 0$$
   - **Zeitschrittverfahren:** Crank-Nicolson mit **Rannacher-Dämpfung** (2–4 implizite Euler-Halbschritte direkt nach Maturity, diskreten Barriere-Beobachtungen und Ex-Dividenden-Sprüngen), um numerische Oszillationen bei Unstetigkeiten (Digitals, Knock-Out-Barrieren) zuverlässig zu eliminieren.
   - **Raumgitter:** Nicht-uniformes, gestrecktes Gitter (z. B. `sinh`-Streckung verdichtet um Spot, Strike und Barrieren).
   - **Solver:** Tridiagonaler Thomas-Algorithmus ($O(N_S)$ pro Zeitschritt) mit wiederverwendbaren Scratch-Buffern (keine Allokationen innerhalb der Zeitschleife).
   - **Barrieren & Exotics:** Kontinuierliche Barrieren als Dirichlet-/Rebate-Randbedingungen; diskret beobachtete Barrieren als Projektionsschritte an den Beobachtungstagen; Reverse Convertibles als Kombination aus Bond/Coupon-Stream + Short Put / Down-and-In Put.

### 3.4 Greeks, Szenarien & Risk-Landschaften
- **Spot-Achse:** Bei einem PDE-Solve fallen PV, $\Delta$ und $\Gamma$ über die gesamte Spot-Achse aus einem einzigen Durchlauf an.
- **Vol-Achse (Vega, Vanna, Volga):** Paralleler Shift der Vol-Fläche (sowie optional Skew-Shifts), parallelisiert über `rayon`. Die Konvention (**Sticky-Strike** vs. **Sticky-Delta**) ist explizit als Enum-Parameter zu modellieren.
- **Zeit-Achse (Theta, Charm, Time-Travel):** Explizite Unterscheidung zwischen dem Vorrücken des Bewertungsdatums $t_0 \to t_0 + \Delta t$ (inkl. Überqueren von Ex-Dividenden-Tagen und Verfallstagen) und reinen Zeitscheiben.

---

## 4. Design-Prinzipien & Rust Coding-Guidelines

1. **Parse, don't validate:**
   - Keine rohen `f64` für Domänengrößen in öffentlichen APIs oder Kern-Structs.
   - Validierte Newtypes mit Smart Constructors (`Result<Self, DomainError>`): z. B. `Spot`, `Strike`, `Volatility`, `TimeToMaturity`, `PositiveF64`, `NonNegativeF64`, `DiscountFactor`, `YieldCurve`, `DividendSchedule`, `LocalVolSurface`.
   - Sobald Typen konstruiert sind, gelten ihre Invarianten (endlich, nicht `NaN`, Strikt-Positivität, Sortierung, Arbitragefreiheit) — der Rechenkern läuft fehlerfrei ohne redundante `if`-Validierungen im Hot Path.

2. **YAGNI & KISS:**
   - Keine vorschnellen Abstraktionen, keine generischen Trait-Hierarchien für Konzepte, die nur einmal existieren.
   - Erst eine klare, mathematisch verifizierte und gut lesbare Implementierung — Optimierungen erst nach Messung.

3. **Explizite Fehlerbehandlung:**
   - Saubere Fehler-Enums (z. B. mit `thiserror` in `risk-core`), Propagation über `Result` und `Option`.
   - **Kein `.unwrap()`, `.expect()` oder `panic!()` in Produktionspfaden** (nur in Unit-Tests und Benchmarks erlaubt).

4. **Idiomatisches Rust:**
   - Bevorzuge Slices (`&[T]`, `&mut [T]`) statt `&Vec<T>` oder `Vec<T>` in Funktionssignaturen.
   - Exhaustive `match` auf Enums (keine versteckten Wildcard-Branches, die neue Instrumente oder Konventionen verschlucken).
   - Unnötiges Cloning vermeiden; im PDE- und Gitter-Hot-Path wiederverwendbare Buffer (z. B. `PdeWorkspace`) nutzen.
   - `clippy` (`-D warnings`) und `rustfmt` konsequent einhalten.

5. **Benchmark-getriebene Optimierung:**
   - Keine Optimierungen „auf Verdacht“ (insbesondere kein `unsafe`, kein manuelles SIMD, keine komplexen Caches) ohne vorherigen und nachherigen `criterion`-Benchmark-Vergleich.

---

## 5. Verifikations- & Test-Standards

Jedes Rechenmodul in `risk-core` wird gegen mathematische Invarianten abgesichert:
- **Analytische Identitäten:** Put-Call-Parität (inkl. Diskontkurve und diskreter/kontinuierlicher Dividenden), Homogenitätseigenschaften, Grenzwerte ($T \to 0$, $\sigma \to 0$, $S \to 0$, $S \to \infty$).
- **Greeks-Konsistenz:** Zentrale Finite-Differenzen-Bumps gegen analytische Formeln für alle Greeks (Delta, Gamma, Vega, Vanna, Volga, Charm, Theta).
- **PDE-Konvergenz:**
  - Im Flat-Vol- / Zero-Dividend-Limit muss die 1D-PDE mit nachweisbarer Konvergenzordnung (räumlich $O(\Delta S^2)$, zeitlich $O(\Delta t^2)$ nach Rannacher) gegen analytisches Black-Scholes & Digital/Barrier konvergieren.
  - Ex-Dividenden-Test: Stetigkeit bzw. korrekter Sprung über $t_i$, keine negativen Preise, Konvergenz bei Gitterverfeinerung.
- **Dupire-Roundtrip-Test:** Re-Pricing der Kalibrierungs-Vanillas mittels 1D-PDE unter der extrahierten $\sigma_{\text{loc}}(S, t)$ muss die Eingangs-Implied-Vols innerhalb definierter Toleranzen reproduzieren.
- **Benchmarks:** `criterion`-Benchmarks für SoA-Portfolio-Evaluation, 1D-PDE-Solve und vollständige Risk-Surface-Generierung.

---

## 6. Meilensteine (Roadmap)

1. **M1 — MVP (`risk-core`):**
   - Validierte Domänentypen (`Spot`, `Strike`, `Volatility`, `TimeToMaturity`, `YieldCurve`, `DividendSchedule`).
   - SoA-Portfolio-Struktur.
   - Analytischer Black-Scholes-Pricer (PV, Delta, Gamma, Vega, Vanna, Volga, Charm, Theta) mit zeitabhängiger Diskontkurve und Escrowed-Dividend-Baseline.
   - `rayon`-basierte Gitter-Evaluation (`RiskSurface`) + erste `criterion`-Benchmarks & Verifikationstests.

2. **M2 — 3D-Visualisierung (`risk-viz`):**
   - Schlankes `eframe` / `egui` + `wgpu`-Fenster.
   - Orbit-Kamera, dynamisches 3D-Höhenfeld-Mesh, Colormap (z. B. divergierend um Null für PnL/Greeks).
   - Live gekoppelte UI-Slider für Marktparameter und Risk-Metrik-Auswahl bei stabilen 60 FPS.

3. **M3 — 1D-PDE-Engine & Emittenten-Realität:**
   - 1D-Crank-Nicolson-PDE-Solver mit Rannacher-Dämpfung, `sinh`-Gitter, zeitabhängigem $r(t), q(t)$ und exakten diskreten Cashdividenden-Sprüngen.
   - Barrier- (Up/Down, In/Out, kontinuierlich & diskret), Digital- und Reverse-Convertible-Payoffs.
   - Realistisches, delta-/vega-neutral gehedgtes Emittenten-Testportfolio + Time-Travel-Scrubbing (inkl. sichtbarer Ex-Dividenden- und Barriere-Klippen).

4. **M4 — Dupire Local Volatility:**
   - Arbitragefreie Implied-Vol-Fläche (z. B. SVI/SSVI) mit No-Arbitrage-Validierung.
   - Dupire-Extraktion $\sigma_{\text{loc}}(S, t)$ konsistent mit $r(t)$ und diskreten Dividenden, integriert in den 1D-PDE-Solver.
   - Dupire-Roundtrip-Tests sowie Sticky-Strike vs. Sticky-Delta Szenario-Landschaften und interaktive Skew/Smile-Controls in `risk-viz`.

5. **M5 — Performance-Eskalation (datengetrieben):**
   - Profiling und gezielte Optimierung auf Basis von `criterion` & Flamegraphs (z. B. explizites SIMD via `wide`, optimierte Thread-Local PDE-Workspaces oder WGSL Compute Shader für Zero-Copy-Rendering).

---

## 7. Arbeitsweise mit dem LLM

- **Erklären, nicht nur dumpen:** Bei nicht-trivialen Rust-Konzepten (Ownership, Lifetimes, Newtype-Muster, `wgpu`-Pipeline-Boilerplate) und bei quantitativen/numerischen Entscheidungen (z. B. Rannacher-Schritte, Dividenden-Sprungbedingung, Dupire-Regularisierung) immer kurz begründen, *warum* genau diese Lösung idiomatisch bzw. numerisch robust ist.
- **Kleine, überprüfbare Schritte:** Änderungen modular und fokussiert halten, sodass jedes Teilmodul einzeln kompiliert, getestet (`cargo test`, `cargo clippy`) und verstanden werden kann.
- **Kein stilles Weg-Optimieren:** Vor jeder Performance-Optimierung (`wide`/SIMD, `unsafe`, komplexe Parallelisierung) erst den aktuellen Benchmark-Stand erheben und dokumentieren.
- **Explizite Modellannahmen:** Wenn in der Quant-Modellierung mehrere Markt-Konventionen existieren (z. B. Cash- vs. Proportional-Tail-Dividenden, Sticky-Strike vs. Sticky-Delta, Tagzählkonventionen), diese offen benennen und abstimmen, statt stillschweigend eine Annahme zu treffen.
