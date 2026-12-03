> Historical implementation report (5 October 2026). This is an archived Italian technical snapshot.
> Current results, including the later 100-episode stress evaluation, are in [RESULTS.md](RESULTS.md);
> current implementation details and limitations are in [METHODOLOGY.md](METHODOLOGY.md).
> Paths and runtime observations in the snapshot refer to its original local workspace.

# Report tecnico — FALCO: hovering tramite Reinforcement Learning

Data: 5 ottobre 2026. Implementazione e prove eseguite nella cartella del progetto, su Windows e CPython 3.12. Il documento finale `REPORT.md` comprende questa analisi, i risultati delle verifiche e un’appendice con il codice effettivamente presente nei file.

## Obiettivo e perimetro

Il task è acquisire e mantenere un punto di hovering a 3 m, partendo già in volo con posizione, orientamento e velocità perturbati. Non è un task di decollo da terra. Il miglioramento comprende una dinamica fisica coerente, una pipeline PPO riprendibile, esperienze raccolte da più simulazioni indipendenti e KPI che distinguono sopravvivenza, cattura del target e stabilità finale.

I parametri disponibili non comprendono misure del drone reale. È quindi possibile correggere l’integrazione e introdurre fenomeni mancanti, ma non dichiarare che la simulazione riproduca quantitativamente FALCO. Le nuove inerzie derivano da una geometria esplicita; drag, motori e vento sono parametri configurabili da identificare.

Le versioni di partenza sono conservate in `legacy/`; i vecchi pesi `.pth`, il mesh OBJ e i risultati storici restano disponibili. Non esiste una repository Git in questa cartella: è stato prodotto anche un diff testuale per rendere le modifiche confrontabili.

## Errori e limiti riscontrati

| Problema originale | Conseguenza | Correzione |
| --- | --- | --- |
| RK4 aggiorna il corpo e subito dopo viene chiamato `stepSimulation()` | PyBullet muove di nuovo il drone: il tempo fisico e la dinamica non coincidono con RK4 | Un solo integratore: PyBullet, gravità reale e forze esterne |
| `setGravity(0,0,0)` e passo Bullet non configurato | Il passo aggiuntivo usa impostazioni diverse da `Ts=0.01` | Passo fisico 0,004 s, azione ogni 0,02 s |
| La seconda riga, prima colonna della matrice R contiene `cpsi*stheta*sphi+cphi*spsi` | Per orientamenti inclinati R non coincide con Rz Ry Rx e può perdere l’ortogonalità | Matrice ottenuta dal quaternione Bullet |
| `getBaseVelocity()` restituisce velocità angolari nel mondo, usate come body rates | Dinamica e cinematica rotazionali incoerenti | Conversione esplicita `omega_body = R.T @ omega_world` |
| Angoli di Eulero integrati, tangente di pitch vicino a ±90° | Singolarità; protezione del solo denominatore non corregge `tan(theta)` | Quaternioni nel motore fisico; R nell’osservazione |
| Momenti roll/pitch usano `l` in entrambe le coordinate del layout X | Se `l` indica il raggio, la leva effettiva risulta troppo grande di sqrt(2) | Coordinate rotori `±l/sqrt(2)` e coppia generata da `r × F` |
| Inerzia isotropa 0,01173 kg m² | Drone 4 kg con inerzia di yaw uguale alle altre, senza geometria coerente | Inerzia principale geometrica e override effettivo in Bullet |
| Scale visuale e collisione differiscono di 100 volte | Contatti non rappresentano il telaio mostrato | Primitive metriche coerenti in URDF |
| Percorso URDF assoluto di una diversa cartella | Progetto non portabile | Risoluzione rispetto a `__file__` |
| Azione raggiunge solo `2*F_hover = 19,62 N`, pur dichiarando un massimo di 30 N | Parte della capacità degli attuatori è inutilizzabile | Mapping a tratti da -1 a +1: zero nominale 9,81 N, estremi 0 e 30 N |
| Forze applicate istantaneamente | Nessuna memoria o ritardo motore | Primo ordine della velocità del rotore e spinta quadratica |
| API Gym vecchia, `done` unico | Timeout non distinto dal terminale; bootstrap GAE errato al limite di tempo | API Gymnasium e contratto VecEnv con `terminal_observation` |
| `log_std` non compare negli ottimizzatori | Varianza non viene aggiornata, i gradienti si accumulano su un parametro escluso | Ottimizzatore della policy SB3: include `log_std`, verificato nei test |
| Ottanta aggiornamenti sull’intero batch di 6.000 campioni | Uso poco efficiente della rete; forte riuso dei medesimi dati | Minibatch PPO, dieci epoche, clipping gradiente e arresto per KL |
| Gaussiane non limitate, clipping eseguito nell’ambiente | Il comando salvato e quello fisicamente applicato differiscono; la densità non descrive la trasformazione eseguita | Gaussiane trasformate con `tanh` e correzione del Jacobiano |
| Ambiente resettato a ogni epoch | Esperienze interrotte artificialmente ai confini degli aggiornamenti | Rollout continui gestiti da SB3 |
| Network copiata in tre script | Possibile divergenza tra training e test | Una policy in `quad_policy.py` |
| Reset crea ogni volta `default_rng(seed)` | Senza seed la sequenza non deriva dall’RNG dell’ambiente | `super().reset(seed=seed)` e `self.np_random` |
| Nessun `physicsClientId` nelle chiamate | Più ambienti possono operare sul client sbagliato | Identificatore esplicito in tutte le chiamate allo stato del mondo |
| KPI da osservazioni clippate ricostruite | Valori fisici troncati, soprattutto velocità | Telemetria SI indipendente dall’osservazione |
| Successo = timeout | Un drone lontano dal target viene classificato come successo | Successo = episodio completo e hold finale stabile |
| Hover definito solo dall’errore di posizione | Un passaggio veloce attraverso il target viene conteggiato | Vincoli congiunti su errore, velocità, tilt e rate |
| Ultima finestra di settling non inclusa e formato di `None` con `.2f` | Falsi mancati settling ed errore di stampa se nessun episodio converge | Conteggio a streak e gestione esplicita dei null |
| Dashboard usa `0.01` fisso e prolunga le traiettorie terminate | Asse del tempo errato; crash estesi artificialmente nel tempo | Tempo nel JSON e linee terminate al loro ultimo campione |

La matrice originaria contiene in particolare una prima voce della seconda riga errata: quella corretta di `Rz Ry Rx` è `sin(psi)*cos(theta)`. La nuova implementazione evita completamente la matrice trigonometrica manuale.

## Modello fisico implementato

### Convenzioni e geometria

Unità SI, asse Z del mondo verso l’alto, spinta lungo +Z del corpo, matrice R dal corpo al mondo. Posizione e velocità traslazionale sono nel mondo; rate p,q,r sono nel corpo. Quaternioni Bullet nell’ordine x,y,z,w.

Il drone ha quattro rotori nel layout X, in ordine (+x,+y), (-x,+y), (-x,-y), (+x,-y), con segni di coppia di yaw -,+,-,+. Per raggio `l=0,15 m`, le coordinate laterali sono ±0,106066 m. Le quattro forze producono roll e pitch per geometria, senza una formula di mixing fisico separata da quella dei punti di applicazione.

Il corpo nominale è una scatola da 3 kg di 0,24 × 0,18 × 0,08 m più quattro masse puntiformi da 0,25 kg ai motori. Per simmetria X, la somma delle distanze quadratiche dei motori dà:

```text
Ixx = (3/12)*(0.18² + 0.08²) + (1.0)*(0.15²/2) = 0.02095 kg m²
Iyy = (3/12)*(0.24² + 0.08²) + (1.0)*(0.15²/2) = 0.02725 kg m²
Izz = (3/12)*(0.24² + 0.18²) + (1.0)*(0.15²)   = 0.04500 kg m²
```

Queste sono stime geometriche, non misure. I momenti soddisfano le disuguaglianze triangolari delle inerzie principali. La randomizzazione usa un fattore comune per non violarle. I parametri effettivi sono impostati con `changeDynamics`, quindi non resta attiva una seconda inerzia discordante nell’URDF.

### Equazioni e integrazione

La dinamica rappresentata è:

```text
m * dv_world/dt = m*g_world + R * [0,0,sum(Fi)] + R * drag_body
I * d(omega_body)/dt + omega_body × (I*omega_body) = torque_body
Fi = kf * gain_i * omega_i²
tau_yaw = sum(spin_i * km * gain_i * omega_i²)
```

L’integrazione rigida e l’orientamento sono demandati a Bullet. A ogni tick si applicano tutte le forze e poi si avanza il mondo esattamente una volta. Ogni comando RL viene mantenuto per cinque tick da 4 ms, quindi l’intervallo di controllo è 20 ms. I contatti con il piano vengono simulati e portano al fallimento del task.

Il termine motore è aggiornato con la soluzione esatta del primo ordine quando il comando è costante nel substep:

```python
self.omega += (self.command_omega - self.omega) * (-np.expm1(-dt / self.motor_tau))
thrust = self.kf * self.motor_gain * self.omega ** 2
```

Il tempo nominale di risposta è 40 ms. Le velocità sono inizializzate al valore nominale di hovering: il task parte già in volo con motori accesi. Zero azione usa il peso nominale, e non il peso casuale privilegiato dell’episodio; l’agente deve compensare gli scostamenti.

La velocità relativa dell’aria viene portata nel corpo e usata per un drag lineare e quadratico componente per componente. Viene applicato anche smorzamento angolare esplicito; il damping automatico Bullet è disattivato per evitare duplicazioni. Il vento segue un processo Ornstein–Uhlenbeck a media zero, discretizzato con decadimento esponenziale e varianza coerente con il passo.

Il ground effect è opzionale, limitato numericamente e spento di default: si tratta di un’approssimazione empirica dipendente dall’altezza, non di un modello aerodinamico validato. Non vengono modellati CFD, downwash tra droni, flapping, variazione di spinta con velocità di avanzamento, batteria, ESC dettagliati o elasticità del telaio. Il mesh OBJ originario è conservato, ma il simulatore usa un telaio semplificato con visuale e collisioni coerenti.

### Domain randomization e curriculum

Alla difficoltà completa, la massa varia di ±10%; un fattore d’inerzia di ±15% viene applicato oltre alla variazione di massa; `kf` varia ±5%; il guadagno di ciascun motore ±3%; la costante motore ±20%; il drag ±20%. Il vento ha deviazione standard stazionaria 0,8 m/s per componente e tempo di correlazione 1,5 s.

Il livello del curriculum cresce con il contatore totale di transizioni e raggiunge 1 dopo un milione di transizioni. I nuovi parametri sono applicati al prossimo reset, evitando di cambiare istantaneamente massa o inerzia durante il volo. Le partenze crescono da ±0,05 m a ±0,70 m per asse; roll/pitch fino a ±0,20 rad, yaw fino a ±0,30 rad; velocità fino a ±0,30 m/s e body rates fino a ±0,20 rad/s. La valutazione usa sempre difficoltà 1.

È un curriculum temporale configurabile, non una garanzia automatica di difficoltà adeguata alla policy. Vento e parametri randomizzati non sono interamente osservabili: il problema presenta incertezza e parziale osservabilità. Per perturbazioni più difficili potrà essere utile una policy ricorrente o uno storico di osservazioni.

## Osservazioni, azioni e reward

| Indici | Informazione | Scaling |
| --- | --- | --- |
| 0:3 | Target meno posizione, nel mondo | 3 m |
| 3:12 | Matrice di rotazione corpo→mondo, flatten per righe | Nessuno |
| 12:15 | Velocità nel mondo | 3 m/s |
| 15:18 | Velocità angolari nel corpo | 10 rad/s |
| 18:22 | Velocità reali dei rotori | Velocità massima nominale |
| 22:26 | Ultimo comando applicato | [-1,1] |

Le 26 osservazioni eliminano le singolarità di Eulero e includono la memoria degli attuatori e il comando precedente, necessario per la penalità di smoothness. Non vengono clippate: lo scaling è fisso e non richiede salvataggio VecNormalize. Il checker Gymnasium segnala i limiti infiniti del Box; è una scelta intenzionale per preservare l’informazione, e gli stati validi sono verificati numericamente dai test.

La policy è una Gaussiana diagonale trasformata con `tanh`. La probabilità delle azioni incorpora la correzione del Jacobiano della trasformazione; le azioni usate da PPO sono quelle applicate all’ambiente, entro [-1,1]. Il clipping nell’ambiente resta una protezione per comandi esterni. L’ottimizzatore include la varianza della policy, come verificato nei test. La distribuzione usata è quella della [documentazione SB3](https://stable-baselines3.readthedocs.io/en/master/common/distributions.html).

Una policy Gaussiana con clipping nell’ambiente può comunque essere formulata correttamente come policy sui comandi latenti: il solo clipping non rende automaticamente invalido PPO. Qui la trasformazione tanh rende esplicita la distribuzione dei comandi limitati e riduce la molteplicità di campioni latenti diversi che portano alla stessa saturazione.

La reward è la somma di termini di prossimità, errore quadratico, velocità, inclinazione geometrica, yaw, rate, sforzo, variazione del comando e bonus hovering. I termini ordinari sono moltiplicati per il tempo di controllo; il costo di fallimento è una tantum di -10. Non esiste un bonus di sopravvivenza che possa da solo essere confuso con il successo. Il drone termina per collisione, tilt >75°, errore >5 m o quota >10 m; a 15 s si verifica invece una truncation.

I timeout richiedono bootstrap sul valore della reale osservazione finale, mentre i terminali fisici no. L’ambiente espone la distinzione prevista da [Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) e il wrapper vettoriale conserva `terminal_observation` e `TimeLimit.truncated`, permettendo a PPO SB3 di gestirla.

## Training PPO e salvataggi

La rete ha due MLP distinti per policy e valore, ciascuno con due layer da 128 unità e Tanh. La riduzione da 256 a 128 unità limita il costo per un’osservazione piccola. PPO usa 256 passi per ambiente, otto ambienti predefiniti, minibatch da 256, dieci epoche, learning rate costante 3e-4, gamma 0,995, GAE lambda 0,95, clip 0,2, limite di gradiente 0,5 e target KL 0,02. Lo std iniziale è exp(-2) e viene appreso. Questi valori costituiscono una configurazione iniziale da valutare sui KPI, non iperparametri universalmente ottimali.

Il costo aggiornamenti passa da 80 full batch alla divisione in minibatch con numero d’epoche contenuto. La raccolta non resetta gli episodi ai confini dei rollout. Non viene più aperta una finestra Tkinter obbligatoria: console e CSV funzionano anche in training headless. PPO su MLP viene avviato in CPU con un thread Torch di default; il numero di processi fisici è configurabile. Le opzioni sono coerenti con le indicazioni della [documentazione PPO SB3](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

I file ZIP conservano rete, configurazione dell’algoritmo e stato dell’ottimizzatore. `config.json` conserva anche la configurazione fisica, lo schema delle osservazioni e le versioni delle librerie. La ripresa continua il contatore e aggiorna il curriculum da esso; ricrea però i mondi fisici. Non promette la continuazione bit per bit di uno stesso rollout.

Se in una ripresa cambia il numero di episodi di validazione, il checkpoint best esistente viene rivalutato con il nuovo numero prima di confrontarlo con la policy corrente. In questo modo i punteggi confrontati usano lo stesso protocollo.

La migliore policy è scelta su seed di validazione fissi a partire da 10.000, tramite ordinamento lessicografico: successo stabile, sopravvivenza, RMSE negativo. Questo evita di preferire un crash breve con errore medio basso a un episodio completo. Il test usa altri seed, a partire da 20.000. Il numero di episodi e il protocollo devono essere mantenuti uguali quando si confrontano modelli; cinque episodi usati nel pilot sono un controllo rapido, non una stima robusta delle prestazioni.

Il salvataggio finale, i checkpoint periodici e il file per interruzione sono automatici. Nuovi esperimenti richiedono una nuova cartella; il programma protegge gli output esistenti dall’avvio accidentale di un training nuovo. Il replay e la valutazione importano la stessa policy, senza copie dell’architettura. I vecchi `.pth` sono incompatibili per dimensione delle osservazioni, mapping azioni e dinamica: non è corretta una conversione cieca dei pesi.

## Simulazioni multiple e parallelismo

| Backend | Esecuzione | Vantaggio | Limite |
| --- | --- | --- | --- |
| `dummy` | N client indipendenti nello stesso processo, seriali | Debug semplice e isolamento dei mondi | Nessun parallelismo fisico |
| `subproc` | N processi con N mondi indipendenti | Parallelismo CPU effettivo | Avvio, RAM e IPC; `spawn` su Windows |
| `multibody` | N droni in un client Bullet condiviso | Un solo avanzamento del mondo per tick e inferenza batched | Loop Python per le forze; nessuna GPU fisica |

Il backend multibody è stato implementato, non solo valutato come possibilità. I droni sono separati di 12 m e hanno collisioni reciproche disabilitate. La gravità e il passo fisico sono condivisi; massa, motori, vento, RNG, reward e stato dell’episodio restano indipendenti. Il reset teletrasporta e reinizializza esclusivamente il drone terminato. Il mondo non viene mai resettato a ogni episodio.

La sequenza è: preparazione degli N comandi, applicazione delle forze a tutti i corpi, un passo Bullet, aggiornamento degli N stati; ripetizione per cinque substep; poi reward e reset dei soli episodi finiti. Il test confronta numericamente questo backend con due mondi separati, usando stessi seed e comandi.

In tutti i backend più droni raccolgono esperienze per una **policy condivisa**. Non si tratta di N policy indipendenti, di RL cooperativo o di addestramento di uno sciame. Per confrontare policy diverse si avviano esperimenti separati, con cartelle e seed distinti. Le distinzioni tra ambienti seriali e processi indipendenti sono descritte dalla [documentazione VecEnv SB3](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html).

## KPI implementati

Hover valido: errore euclideo ≤0,3 m, velocità ≤0,3 m/s, inclinazione del body Z rispetto al verticale ≤10°, velocità angolare ≤0,5 rad/s. Tutti i vincoli devono valere contemporaneamente.

| KPI | Significato e interpretazione |
| --- | --- |
| `success_rate` | Frazione di episodi completi con almeno 2 s di hover continuo alla fine |
| `survival_rate` | Frazione che raggiunge il timeout, indipendentemente dall’hover |
| `success_ci95` | Intervallo binomiale Wilson 95%; rende visibile l’incertezza con pochi episodi |
| `hover_time_s`, `hover_fraction` | Tempo e frazione trascorsi rispettando tutti i vincoli |
| `longest_hover_s` | Massimo hold continuo raggiunto, anche prima della fine |
| `settling_time_s` | Primo istante del primo hold valido di almeno 2 s; null se mai raggiunto |
| `position_rmse_m`, `axis_rmse_m` | Errore RMS totale e per asse, da posizione fisica |
| `p95_error_m`, `max_error_m` | Errori elevati e picchi, oltre alla sola media |
| `tail_error_m` | Errore medio negli ultimi min(5 s, durata), anche in caso di crash |
| `steady_state_error_m` | Errore finale solo per episodi completi di almeno 5 s; null per i fallimenti |
| `post_capture_max_error_m` | Massima distanza dopo il primo ingresso nel raggio; null se mai entrato |
| `yaw_rmse_deg` | Errore RMS di yaw rispetto al riferimento zero |
| `max_tilt_deg`, `mean_tilt_deg` | Tilt geometrico, non massimo di roll e pitch |
| `mean_speed_ms`, `mean_ang_speed_rads` | Velocità traslazionale e angolare medie |
| `ctrl_effort` | Media della somma dei comandi al quadrato, non energia elettrica |
| `action_slew_rms_per_s` | RMS della variazione dei comandi divisa per dt |
| `saturation_fraction` | Frazione di campioni-motore con abs(action) ≥0,98 |
| `thrust_impulse_ns` | Integrale della somma delle spinte, in N s |
| `induced_power_proxy_integral` | Integrale di sum(F_i^1,5), proxy relativo di potenza indotta; non joule |
| Cause di termine | Timeout, flip, collisione, fuori dominio |

Il nome `settling_time_s` è conservato, ma misura la prima cattura con hold minimo, non la permanenza nel tubo d’errore per tutto il tempo successivo. La stabilità finale è valutata dal successo. `overshoot_m` resta un alias compatibile per la massima distanza dopo cattura; non è il classico overshoot monodimensionale di una risposta al gradino.

I campioni iniziano a t=dt: il tempo di cattura tiene conto di questo e include anche l’ultima finestra possibile. Le medie dei campi null si calcolano solo sugli episodi validi e vengono accompagnate dal conteggio. Non vengono sostituiti i fallimenti con zero. La dashboard ora è un documento HTML completo, offline, mostra tutte le traiettorie senza estendere i crash e rifiuta i JSON v1 con definizioni incompatibili.

Per dichiarare un miglioramento di prestazioni: confrontare nominale/randomizzato/stress sugli stessi seed, verificare prima successo e collisioni, poi RMSE, P95, cattura e smoothness. Un reward più alto, da solo, non basta. Un criterio iniziale proposto è successo ≥95% su almeno 100 episodi randomizzati, nessuna collisione nei test nominali, e andamento dei KPI stabile su più seed di training. È una soglia proposta per gli esperimenti, non un risultato già ottenuto né una certificazione operativa.

## Avvio, salvataggio e valutazione

La procedura operativa completa, con comandi PowerShell, è nel `README.md` ed è inclusa nell’appendice del report. La sequenza è:

1. Usare il Python della `.venv` già predisposta, oppure creare una nuova `.venv` con CPython 3.12 e installare `requirements-lock.txt`.
2. Eseguire i test di regressione.
3. Eseguire `benchmark_quad.py` per scegliere numero di ambienti e backend sulla macchina.
4. Avviare `RL_code_quadcopt.py` in una cartella nuova, con fisica e numero di transizioni scelti.
5. Lasciare al programma il salvataggio di checkpoint, best e final; Ctrl+C conserva un modello riprendibile.
6. Valutare `best_model.zip` su seed di test con scenari nominale, randomizzato e stress.
7. Caricare il JSON v2 nella dashboard e controllare i KPI.
8. Avviare `test_quad.py` per il replay grafico, mantenendo insieme modello, `config.json` e versione del codice.
9. Riprendere con `--resume` se il task non è ancora appreso; `--timesteps` indica campioni aggiuntivi.

## Calibrazione e passi successivi

Misurare massa totale, centro di massa e posizione dei rotori; stimare o misurare i momenti principali; ricavare `kf`, `km`, spinta massima e risposta del motore con prove al banco; identificare drag da dati di volo o test controllati. Aggiornare configurazione e geometria insieme quando cambia il telaio. La randomizzazione deve essere centrata sui valori misurati e usare intervalli motivati dai dati.

Il modello non include latenza di comunicazione, filtri IMU, bias persistenti, controllo ESC dettagliato o stato batteria. Il rumore opzionale è semplice e non rappresenta un sistema completo di stima dello stato. Per trasferire una policy sul drone sarà necessario riprodurre il contratto di osservazioni e azioni dell’hardware e valutare ritardi, filtri e dinamica reale.

Possibili estensioni tecniche: identificazione dei parametri; curriculum basato sul successo anziché solo sul tempo; più seed indipendenti; controller classico come confronto; policy ricorrente per i disturbi nascosti; modelli rotoristici più ricchi; simulatore GPU quando il profiling dimostra che è utile. Il benchmark attuale riguarda Bullet CPU e non permette di stimare uno speedup GPU.

Le chiamate di forza, i riferimenti LINK_FRAME/WORLD_FRAME e le convenzioni Bullet sono documentati nella [guida ufficiale PyBullet](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html). I controlli fisici e il confronto tra backend restano la prova locale dell’implementazione adottata.

## Verifiche e risultati misurati
**Test automatici: 15, errori/fallimenti: 0.** Evidenza: `validation/test_results.xml`.
Le prove coprono API Gymnasium, hovering nominale, caduta libera, risposta motori, segni delle coppie, conversione dei rate, RNG e isolamento dei client, azioni invalide, collisione/timeout, equivalenza multibody e mondi separati, reset locale, tre backend, densità tanh, ottimizzazione di log_std, ricaricamento con ottimizzatore e KPI con finestre al bordo.
Ambiente: Windows-11-10.0.26200-SP0, Python 3.12.14. Le versioni complete sono in `requirements-lock.txt`. `pip check` non segnala dipendenze incompatibili. La dashboard supera verifica sintattica JavaScript e prova DOM/canvas su JSON reali, con rifiuto dei v1 e ricaricamento. Rendering GUI e aspetto visuale nel browser non verificati automaticamente.

Benchmark fisico: 300 passi vettoriali, 3 ripetizioni, 20 passi di warmup, comando zero e parametri nominali. Mediana delle transizioni/s; startup escluso dal throughput.

| Backend | Ambienti | Transizioni/s | Startup medio s |
| --- | ---: | ---: | ---: |
| dummy | 1 | 3686 | 0.009 |
| dummy | 4 | 3905 | 0.029 |
| dummy | 8 | 4035 | 0.058 |
| multibody | 1 | 4083 | 0.008 |
| multibody | 4 | 4094 | 0.009 |
| multibody | 8 | 4436 | 0.010 |
| subproc | 1 | 1901 | 1.599 |
| subproc | 4 | 5942 | 1.718 |
| subproc | 8 | 6758 | 2.484 |

Il throughput è specifico della macchina e del carico. Non comprende policy, backward e validazione; non va tradotto direttamente in durata del training. Il costo di avvio dei processi rende subproc meno adatto a prove molto brevi.

Training `smoke`: stato `completed`, contatore 8,192 transizioni, durata ultima invocazione 5.33 s.

Training `smoke_resumed`: stato `completed`, contatore 9,472 transizioni, durata ultima invocazione 1.74 s.

Training `pilot`: stato `completed`, contatore 1,001,472 transizioni, durata ultima invocazione 192.26 s.

La prima ripresa smoke è stata verificata da 8.192 a 9.216 transizioni, passando dal backend multibody a subproc; una seconda ripresa di 256 transizioni verifica anche il cambio di protocollo da due a tre episodi di validazione. Il pilot è stato avviato da zero e poi ripreso; i log originali sono in `validation/pilot_log.txt` e `validation/pilot_resume_log.txt`.

| Valutazione | Episodi | Successo | Sopravvivenza | RMSE m | Hover s medio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Comando zero | 10 | 0.0% | 0.0% | 1.154 | 0.00 |
| Smoke 8.192 | 10 | 0.0% | 0.0% | 1.350 | 0.00 |
| Pilot 262.144 | 20 | 20.0% | 100.0% | 0.373 | 5.79 |
| Pilot finale nominale | 30 | 100.0% | 100.0% | 0.152 | 13.64 |
| Pilot finale randomizzato | 30 | 100.0% | 100.0% | 0.168 | 13.63 |
| Pilot finale stress | 30 | 93.3% | 100.0% | 0.201 | 13.28 |

I risultati sono quelli effettivamente registrati nei JSON di `validation/`. Il riferimento comando zero non è un controllore a feedback. I fallimenti brevi possono avere RMSE minore: leggere sempre durata e sopravvivenza insieme all’errore. Il pilot non sostituisce un esperimento con più seed di training o una verifica sul drone reale.

Scenario nominale: checkpoint a 1,001,472 transizioni; IC Wilson 95% successo [88.6%, 100.0%], errore finale medio 0.059 m, cattura media 1.380 s, collisioni 0.0%.

Scenario randomizzato: checkpoint a 1,001,472 transizioni; IC Wilson 95% successo [88.6%, 100.0%], errore finale medio 0.089 m, cattura media 1.395 s, collisioni 0.0%.

Scenario stress: checkpoint a 1,001,472 transizioni; IC Wilson 95% successo [78.7%, 98.2%], errore finale medio 0.127 m, cattura media 1.659 s, collisioni 0.0%.

## Appendice — codice implementato e istruzioni operative

I blocchi seguenti sono estratti integralmente dai file finali. Il diff `code_changes.diff` confronta le versioni originali conservate in `legacy/` con queste implementazioni.

### `quad_env.py`

```python
"""Gymnasium hover task; PyBullet is the only rigid-body integrator (SI units)."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data


@dataclass(frozen=True)
class QuadConfig:
    mass: float = 4.0
    gravity: float = 9.81
    arm_length: float = 0.15  # centre-to-rotor radius, X layout
    inertia: tuple = (0.02095, 0.02725, 0.045)
    kf: float = 6.11e-8  # N/(rad/s)^2
    km: float = 1.5e-9  # Nm/(rad/s)^2
    max_thrust: float = 30.0  # N per motor, nominal
    motor_tau: float = 0.04  # rotor-speed time constant [s]
    linear_drag: float = 0.15  # N/(m/s)
    quadratic_drag: float = 0.08  # N/(m/s)^2, componentwise
    angular_drag: float = 0.002  # Nm/(rad/s)
    physics_dt: float = 0.004
    control_dt: float = 0.02
    episode_seconds: float = 15.0
    target: tuple = (0.0, 0.0, 3.0)
    randomize: bool = True
    curriculum: float = 1.0
    wind_std: float = 0.8  # stationary OU standard deviation [m/s]
    wind_tau: float = 1.5
    sensor_noise: float = 0.0  # std in scaled observation units
    ground_effect: bool = False  # empirical approximation; off until calibrated
    prop_radius: float = 0.10
    hover_radius: float = 0.3
    hover_speed: float = 0.3
    hover_tilt_deg: float = 10.0
    hover_angular_speed: float = 0.5
    success_hold_s: float = 2.0

    def __post_init__(self):
        positive = ('mass', 'gravity', 'arm_length', 'kf', 'km', 'max_thrust', 'motor_tau',
                    'physics_dt', 'control_dt', 'episode_seconds', 'wind_tau', 'prop_radius',
                    'hover_radius', 'hover_speed', 'hover_tilt_deg', 'hover_angular_speed', 'success_hold_s')
        for name in positive:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('linear_drag', 'quadratic_drag', 'angular_drag', 'wind_std', 'sensor_noise'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0 <= self.curriculum <= 1:
            raise ValueError('curriculum must lie in [0, 1]')
        if len(self.inertia) != 3 or min(self.inertia) <= 0 or not np.isfinite(self.inertia).all():
            raise ValueError('inertia requires three positive principal moments')
        if 2 * max(self.inertia) > sum(self.inertia) + 1e-12:
            raise ValueError('principal moments must satisfy triangle inequalities')
        if len(self.target) != 3 or not np.isfinite(self.target).all() or self.target[2] < 1:
            raise ValueError('target must be finite xyz with altitude >= 1 m')
        ratio = self.control_dt / self.physics_dt
        if not math.isclose(ratio, round(ratio), abs_tol=1e-9) or ratio < 1:
            raise ValueError('control_dt must be an integer multiple of physics_dt')
        if self.episode_seconds < self.control_dt or self.success_hold_s > self.episode_seconds:
            raise ValueError('episode too short')
        if self.max_thrust <= self.mass * self.gravity / 4:
            raise ValueError('insufficient thrust for nominal hover')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
        return cls(**data)


def create_world(config, render=False):
    client = p.connect(p.GUI if render else p.DIRECT)
    if client < 0:
        raise RuntimeError('PyBullet connection failed')
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -config.gravity, physicsClientId=client)
    p.setTimeStep(config.physics_dt, physicsClientId=client)
    p.setRealTimeSimulation(0, physicsClientId=client)
    p.setPhysicsEngineParameter(numSolverIterations=50, deterministicOverlappingPairs=1,
                               physicsClientId=client)
    plane = p.loadURDF('plane.urdf', physicsClientId=client)
    return client, plane


class QuadcopterEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 50}
    observation_version = 2

    def __init__(self, render=False, config=None, *, client=None, plane=None, origin=(0, 0, 0)):
        super().__init__()
        self.config = config or QuadConfig()
        self.render_mode = 'human' if render else None
        self._owns_client = client is None
        if self._owns_client:
            client, plane = create_world(self.config, render)
        self.client, self.plane_id = client, plane
        self.origin = np.asarray(origin, dtype=float)
        self.target_position = np.array(self.config.target, dtype=float)
        self.drone = p.loadURDF(str(Path(__file__).with_name('quadrotor.urdf')),
                               (self.origin + self.target_position).tolist(),
                               flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client)
        p.changeDynamics(self.drone, -1, linearDamping=0, angularDamping=0,
                         restitution=0, lateralFriction=.6, physicsClientId=self.client)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        # error xyz, R body->world, world velocity, body rates, rotor speeds, previous action.
        self.observation_space = spaces.Box(-np.inf, np.inf, (26,), np.float32)
        a = self.config.arm_length / np.sqrt(2)
        self.rotor_positions = np.array([[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0]])
        self.spin = np.array([-1, 1, -1, 1])
        self.nominal_hover = self.config.mass * self.config.gravity / 4
        self.max_omega = np.sqrt(self.config.max_thrust / self.config.kf)
        self.substeps = round(self.config.control_dt / self.config.physics_dt)
        self.max_steps = math.ceil(self.config.episode_seconds / self.config.control_dt)
        self.Ts = self.config.control_dt
        self.curriculum = self.config.curriculum
        self._closed = False
        self._needs_reset = True

    def set_curriculum(self, level):
        if not np.isfinite(level) or not 0 <= level <= 1:
            raise ValueError('curriculum must lie in [0, 1]')
        self.curriculum = float(level)  # takes effect on next reset only

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng, c, level = self.np_random, self.config, self.curriculum
        dr = level if c.randomize else 0.0
        self.mass = c.mass * rng.uniform(1 - .1 * dr, 1 + .1 * dr)
        self.inertia = np.array(c.inertia) * (self.mass / c.mass) * rng.uniform(1 - .15 * dr, 1 + .15 * dr)
        self.kf = c.kf * rng.uniform(1 - .05 * dr, 1 + .05 * dr)
        self.motor_gain = rng.uniform(1 - .03 * dr, 1 + .03 * dr, 4)
        self.motor_tau = c.motor_tau * rng.uniform(1 - .2 * dr, 1 + .2 * dr)
        self.drag_scale = rng.uniform(1 - .2 * dr, 1 + .2 * dr)
        p.changeDynamics(self.drone, -1, mass=self.mass, localInertiaDiagonal=self.inertia.tolist(),
                         physicsClientId=self.client)
        pos = self.target_position + rng.uniform(-1, 1, 3) * (.05 + .65 * level)
        angles = rng.uniform(-1, 1, 3) * np.array([.02 + .18 * level, .02 + .18 * level, .3 * level])
        vel = rng.uniform(-.3, .3, 3) * level
        rates_body = rng.uniform(-.2, .2, 3) * level
        pos = np.asarray(options.get('position', pos), dtype=float)
        angles = np.asarray(options.get('euler', angles), dtype=float)
        vel = np.asarray(options.get('velocity', vel), dtype=float)
        rates_body = np.asarray(options.get('body_rates', rates_body), dtype=float)
        for vector in (pos, angles, vel, rates_body):
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError('reset vectors must be finite xyz triples')
        quat = p.getQuaternionFromEuler(angles)
        rotation = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        p.resetBasePositionAndOrientation(self.drone, (pos + self.origin).tolist(), quat,
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.drone, vel.tolist(), (rotation @ rates_body).tolist(),
                            physicsClientId=self.client)
        self.omega = np.full(4, np.sqrt(self.nominal_hover / c.kf))
        self.previous_action = np.zeros(4)
        self.action = np.zeros(4)
        self.command_omega = self.omega.copy()
        self.thrusts = self.kf * self.motor_gain * self.omega ** 2
        self.wind = rng.normal(0, c.wind_std * dr, 3)
        self.wind_scale = dr
        self.timesteps = self.hover_streak = self.longest_hover_streak = 0
        self._needs_reset = False
        self._refresh_state()
        return self._observation(), self._info()

    def _refresh_state(self):
        pos, quat = p.getBasePositionAndOrientation(self.drone, physicsClientId=self.client)
        vel, omega_world = p.getBaseVelocity(self.drone, physicsClientId=self.client)
        self.position = np.array(pos) - self.origin
        self.quaternion = np.array(quat)
        self.rotation = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        self.velocity = np.array(vel)
        self.body_rates = self.rotation.T @ np.asarray(omega_world)
        self.tilt = float(np.arccos(np.clip(self.rotation[2, 2], -1, 1)))
        self.yaw = float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))
        self.distance = float(np.linalg.norm(self.target_position - self.position))

    def _prepare_action(self, action):
        if self._needs_reset:
            raise RuntimeError('reset() required before step() or after episode end')
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('action must contain four finite motor commands')
        self.action = np.clip(action, -1, 1)
        force = self.nominal_hover + np.where(self.action >= 0,
                    self.action * (self.config.max_thrust - self.nominal_hover),
                    self.action * self.nominal_hover)
        self.command_omega = np.sqrt(force / self.config.kf)

    def _apply_forces(self):
        c, dt = self.config, self.config.physics_dt
        self.omega += (self.command_omega - self.omega) * (-np.expm1(-dt / self.motor_tau))
        thrust = self.kf * self.motor_gain * self.omega ** 2
        if c.ground_effect:
            h = max(self.position[2], c.prop_radius)
            thrust = thrust * min(1.2, 1 / (1 - (c.prop_radius / (4 * h)) ** 2))
        self.thrusts = thrust.copy()
        for rotor in range(4):
            p.applyExternalForce(self.drone, -1, [0, 0, float(thrust[rotor])],
                                 self.rotor_positions[rotor].tolist(), p.LINK_FRAME,
                                 physicsClientId=self.client)
        torque = -c.angular_drag * self.body_rates
        torque[2] += float(np.dot(self.spin, c.km * self.motor_gain * self.omega ** 2))
        p.applyExternalTorque(self.drone, -1, torque.tolist(), p.LINK_FRAME, physicsClientId=self.client)
        decay = np.exp(-dt / c.wind_tau)
        self.wind = decay * self.wind + self.np_random.normal(0, c.wind_std * self.wind_scale
                                                             * np.sqrt(1 - decay ** 2), 3)
        relative_body = self.rotation.T @ (self.velocity - self.wind)
        drag_body = -self.drag_scale * (c.linear_drag * relative_body
                                  + c.quadratic_drag * np.abs(relative_body) * relative_body)
        p.applyExternalForce(self.drone, -1, drag_body.tolist(), [0, 0, 0], p.LINK_FRAME,
                             physicsClientId=self.client)

    def step(self, action):
        if not self._owns_client:
            raise RuntimeError('shared-world environments must be stepped by MultiBodyVecEnv')
        self._prepare_action(action)
        for _ in range(self.substeps):
            self._apply_forces()
            p.stepSimulation(physicsClientId=self.client)
            self._refresh_state()
        return self._finish_step()

    def _is_hover(self):
        c = self.config
        return bool(self.distance <= c.hover_radius and np.linalg.norm(self.velocity) <= c.hover_speed
                    and self.tilt <= np.radians(c.hover_tilt_deg)
                    and np.linalg.norm(self.body_rates) <= c.hover_angular_speed)

    def _finish_step(self):
        self.timesteps += 1
        hovering = self._is_hover()
        self.hover_streak = self.hover_streak + 1 if hovering else 0
        self.longest_hover_streak = max(self.longest_hover_streak, self.hover_streak)
        terms = {
            'position': 2 * np.exp(-2 * self.distance ** 2) - .3 * min(self.distance ** 2, 25),
            'velocity': -.2 * float(self.velocity @ self.velocity),
            'tilt': -.5 * self.tilt ** 2, 'yaw': -.05 * (1 - np.cos(self.yaw)),
            'rates': -.02 * float(self.body_rates @ self.body_rates),
            'effort': -.02 * float(np.mean(self.action ** 2)),
            'smoothness': -.05 * float(np.mean((self.action - self.previous_action) ** 2)),
            'hover': 1.0 if hovering else 0.0,
        }
        reward = self.config.control_dt * sum(terms.values())
        contact = bool(p.getContactPoints(bodyA=self.drone, bodyB=self.plane_id, physicsClientId=self.client))
        reason = None
        if contact or self.position[2] < .08:
            reason = 'collision'
        elif self.tilt > np.radians(75):
            reason = 'flip'
        elif self.distance > 5 or self.position[2] > 10:
            reason = 'out_of_bounds'
        terminated = reason is not None
        truncated = bool(self.timesteps >= self.max_steps and not terminated)
        if terminated:
            reward -= 10
        self.previous_action = self.action.copy()
        info = self._info()
        info['reward_terms'] = terms
        info['termination'] = reason or ('timeout' if truncated else None)
        if terminated:
            info['is_success'] = False
        self._needs_reset = terminated or truncated
        return self._observation(), float(reward), terminated, truncated, info

    def _observation(self):
        obs = np.concatenate(((self.target_position - self.position) / 3, self.rotation.ravel(),
                              self.velocity / 3, self.body_rates / 10,
                              self.omega / self.max_omega, self.previous_action))
        if self.config.sensor_noise:
            idx = np.r_[0:3, 12:18]
            obs[idx] += self.np_random.normal(0, self.config.sensor_noise, len(idx))
        return obs.astype(np.float32)

    def _info(self):
        return {'position': self.position.copy(), 'velocity': self.velocity.copy(),
                'body_rates': self.body_rates.copy(), 'quaternion': self.quaternion.copy(),
                'dist': self.distance, 'speed': float(np.linalg.norm(self.velocity)),
                'tilt': self.tilt, 'yaw': self.yaw, 'angular_speed': float(np.linalg.norm(self.body_rates)),
                'rotor_speeds': self.omega.copy(),
                'thrusts': self.thrusts.copy(),
                'action': self.previous_action.copy(), 'hover': self._is_hover(),
                'is_success': bool(self.timesteps >= self.max_steps
                                   and self.hover_streak * self.Ts >= self.config.success_hold_s),
                'sim_time_s': self.timesteps * self.Ts, 'mass': self.mass,
                'curriculum': self.curriculum, 'wind': self.wind.copy()}

    def render(self):
        if self.render_mode == 'human':
            p.resetDebugVisualizerCamera(2.5, 45, -25, (self.origin + self.position).tolist(),
                                         physicsClientId=self.client)

    def close(self):
        if not self._closed and self._owns_client and p.isConnected(self.client):
            p.disconnect(self.client)
        self._closed = True
```

### `quadrotor.urdf`

```xml
<?xml version="1.0"?>
<robot name="falco_rigid_quad">
  <!-- SI: 3 kg box (0.24 x 0.18 x 0.08 m), four 0.25 kg point motors
       at radial distance 0.15 m. Aggregate inertia; uncalibrated estimates. -->
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="4.0"/>
      <inertia ixx="0.02095" iyy="0.02725" izz="0.045" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <geometry><box size="0.24 0.18 0.08"/></geometry>
      <material name="body"><color rgba="0.18 0.26 0.38 1"/></material>
    </visual>
    <visual>
      <origin rpy="0 0 0.78539816339"/>
      <geometry><box size="0.3 0.025 0.02"/></geometry>
      <material name="arms"><color rgba="0.9 0.35 0.1 1"/></material>
    </visual>
    <visual>
      <origin rpy="0 0 -0.78539816339"/>
      <geometry><box size="0.3 0.025 0.02"/></geometry><material name="arms"/>
    </visual>
    <collision><geometry><box size="0.24 0.18 0.08"/></geometry></collision>
    <collision><origin rpy="0 0 0.78539816339"/><geometry><box size="0.3 0.025 0.02"/></geometry></collision>
    <collision><origin rpy="0 0 -0.78539816339"/><geometry><box size="0.3 0.025 0.02"/></geometry></collision>
  </link>
</robot>
```

### `quad_policy.py`

```python
"""One policy definition shared by training, checkpoint loading and evaluation."""
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class SquashedActorCriticPolicy(ActorCriticPolicy):
    """Tanh Gaussian with the Jacobian correction in PPO log probabilities."""
    def _build(self, lr_schedule):
        self.action_dist = SquashedDiagGaussianDistribution(self.action_space.shape[0])
        self._squash_output = True
        super()._build(lr_schedule)
```

### `quad_vec_env.py`

```python
"""Independent rollouts: serial clients, spawned processes, or a shared Bullet world."""
from functools import partial
import numpy as np
import pybullet as p
from stable_baselines3.common.vec_env import VecEnv, DummyVecEnv, SubprocVecEnv, VecMonitor
from quad_env import QuadConfig, QuadcopterEnv, create_world


class MultiBodyVecEnv(VecEnv):
    """N isolated rigid bodies, one world step per physics tick, batched policy inference.

    This is shared-world batching, not GPU physics or cooperative multi-agent RL.
    A reset affects only its body's state; drone-drone collisions are disabled.
    """
    def __init__(self, num_envs, config=None):
        if num_envs < 1:
            raise ValueError('num_envs must be positive')
        c = config or QuadConfig()
        self.client, self.plane = create_world(c)
        self.closed = False
        p.setCollisionFilterGroupMask(self.plane, -1, 1, 2, physicsClientId=self.client)
        self.envs = [QuadcopterEnv(config=c, client=self.client, plane=self.plane,
                                 origin=(12 * i, 0, 0)) for i in range(num_envs)]
        for env in self.envs:
            p.setCollisionFilterGroupMask(env.drone, -1, 2, 1, physicsClientId=self.client)
        self.actions = None
        super().__init__(num_envs, self.envs[0].observation_space, self.envs[0].action_space)

    def reset(self):
        observations = []
        for i, env in enumerate(self.envs):
            obs, self.reset_infos[i] = env.reset(seed=self._seeds[i], options=self._options[i])
            observations.append(obs)
        self._reset_seeds()
        self._reset_options()
        self.actions = None
        return np.stack(observations)

    def step_async(self, actions):
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (self.num_envs, 4) or not np.isfinite(actions).all():
            raise ValueError('actions require shape (num_envs, 4) and finite values')
        self.actions = actions.copy()

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError('call step_async before step_wait')
        for env, action in zip(self.envs, self.actions):
            env._prepare_action(action)
        for _ in range(self.envs[0].substeps):
            for env in self.envs:
                env._apply_forces()
            p.stepSimulation(physicsClientId=self.client)
            for env in self.envs:
                env._refresh_state()
        observations, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env._finish_step()
            done = terminated or truncated
            info['TimeLimit.truncated'] = truncated and not terminated
            if done:
                info['terminal_observation'] = obs.copy()
                obs, self.reset_infos[i] = env.reset()
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        self.actions = None
        return np.stack(observations), np.asarray(rewards, dtype=np.float32), np.asarray(dones), infos

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.envs[i], attr_name) for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        for i in self._get_indices(indices):
            setattr(self.envs[i], attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self.envs[i], method_name)(*method_args, **method_kwargs)
                for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def close(self):
        if not self.closed:
            for env in self.envs:
                env.close()
            if p.isConnected(self.client):
                p.disconnect(self.client)
            self.closed = True


def make_vec_env(num_envs=8, backend='multibody', config=None, seed=42, monitor_file=None):
    if num_envs < 1:
        raise ValueError('num_envs must be positive')
    config = config or QuadConfig()
    if backend == 'multibody':
        env = MultiBodyVecEnv(num_envs, config)
    elif backend in ('dummy', 'subproc'):
        factories = [partial(QuadcopterEnv, config=config) for _ in range(num_envs)]
        env = (SubprocVecEnv(factories, start_method='spawn') if backend == 'subproc'
               else DummyVecEnv(factories))
    else:
        raise ValueError(f'Unknown backend: {backend}')
    env.seed(seed)
    return VecMonitor(env, filename=monitor_file, info_keywords=('is_success',))
```

### `RL_code_quadcopt.py`

```python
"""PPO training with independent rollouts, held-out KPI selection and resumable saves."""
import argparse
from dataclasses import replace
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import time
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from quad_env import QuadConfig, QuadcopterEnv
from quad_policy import SquashedActorCriticPolicy
from quad_vec_env import make_vec_env
from eval_quad import evaluate, load_config


class TrainingCallback(BaseCallback):
    def __init__(self, output, config, eval_every, eval_episodes, checkpoint_every, curriculum_steps):
        super().__init__()
        self.output, self.config = Path(output), config
        self.eval_every, self.eval_episodes = eval_every, eval_episodes
        self.checkpoint_every, self.curriculum_steps = checkpoint_every, curriculum_steps
        self.last_eval = self.last_checkpoint = 0
        self.last_curriculum = -1
        self.best_score = (-1., -1., -float('inf'))
        best_file = self.output / 'best_metrics.json'
        if best_file.exists():
            self.best_score = tuple(json.loads(best_file.read_text(encoding='utf-8'))['selection_score'])

    def _on_training_start(self):
        self.last_eval = self.last_checkpoint = self.model.num_timesteps
        self._curriculum()
        best_file = self.output / 'best_metrics.json'
        if best_file.exists():
            previous = json.loads(best_file.read_text(encoding='utf-8'))
            # Re-score the existing best on the same validation protocol if its size changed.
            if previous['n_episodes'] != self.eval_episodes:
                best = PPO.load(self.output / 'best_model.zip', device='cpu')
                result = evaluate(best, replace(self.config, curriculum=1.),
                                  episodes=self.eval_episodes, seed=10000)
                a = result['aggregate']
                self.best_score = (a['success_rate'], a['survival_rate'], -a['position_rmse_m_mean'])
                result.update(timesteps=best.num_timesteps, selection_score=self.best_score)
                best_file.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')

    def _curriculum(self):
        level = 1. if self.curriculum_steps == 0 else min(1., self.model.num_timesteps / self.curriculum_steps)
        # Reduce process IPC: update at 1% increments, applied on each environment's next reset.
        level = round(level, 2)
        if level != self.last_curriculum:
            self.training_env.env_method('set_curriculum', level)
            self.last_curriculum = level
            self.logger.record('task/curriculum', level)

    def validate(self):
        result = evaluate(self.model, replace(self.config, curriculum=1.),
                          episodes=self.eval_episodes, seed=10000)
        a = result['aggregate']
        # Survival matters before comparing trajectory error of crashes vs full episodes.
        score = (a['success_rate'], a['survival_rate'], -a['position_rmse_m_mean'])
        result.update(timesteps=self.model.num_timesteps, selection_score=score)
        (self.output / 'last_validation.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        for key in ('success_rate', 'survival_rate', 'position_rmse_m_mean', 'hover_fraction_mean'):
            self.logger.record(f'validation/{key}', a[key])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output / 'best_model')
            (self.output / 'best_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(f"Validation @ {self.model.num_timesteps}: success={a['success_rate']:.1%}, "
              f"survival={a['survival_rate']:.1%}, RMSE={a['position_rmse_m_mean']:.3f}m", flush=True)

    def _on_step(self):
        self._curriculum()
        if self.model.num_timesteps - self.last_checkpoint >= self.checkpoint_every:
            self.model.save(self.output / f'checkpoint_{self.model.num_timesteps}')
            self.last_checkpoint = self.model.num_timesteps
        if self.model.num_timesteps - self.last_eval >= self.eval_every:
            self.validate()
            self.last_eval = self.model.num_timesteps
        return True

    def _on_training_end(self):
        self.validate()


def train(args):
    if min(args.timesteps, args.n_envs, args.n_steps, args.batch_size, args.eval_every,
           args.eval_episodes, args.checkpoint_every, args.threads) < 1 or args.curriculum_steps < 0:
        raise ValueError('training counts must be positive; curriculum steps may be zero')
    if args.resume and args.config:
        raise ValueError('resume uses the checkpoint environment; --config is not allowed')
    if args.resume:
        config = load_config(args.resume)
    else:
        config = QuadConfig.from_dict(json.loads(Path(args.config).read_text(encoding='utf-8'))) if args.config else QuadConfig()
    output = Path(args.out)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'{output} is nonempty: use a new --out or --resume')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    metadata = {'observation_version': QuadcopterEnv.observation_version,
                'environment': config.to_dict(), 'arguments': vars(args),
                'versions': {pkg: version(pkg) for pkg in ('numpy', 'torch', 'pybullet', 'gymnasium', 'stable-baselines3')}}
    if not args.resume:
        (output / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    else:
        cfg_file = output / 'config.json'
        if cfg_file.exists():
            previous = json.loads(cfg_file.read_text(encoding='utf-8'))
            if QuadConfig.from_dict(previous['environment']) != config:
                raise ValueError('output belongs to a different environment')
        else:
            cfg_file.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (output / f'resume_{time.time_ns()}.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    initial_level = 1. if args.curriculum_steps == 0 else 0.
    env = make_vec_env(args.n_envs, args.backend, replace(config, curriculum=initial_level), args.seed,
                       str(output / f'episodes_{time.time_ns()}'))
    model = None
    started = time.perf_counter()
    status = 'initializing'
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device=args.device)
            level = 1. if args.curriculum_steps == 0 else min(1., model.num_timesteps / args.curriculum_steps)
            env.env_method('set_curriculum', level)
        else:
            if args.n_steps * args.n_envs < 2 or args.batch_size < 2:
                raise ValueError('PPO rollout and minibatch sizes must be >= 2')
            if args.n_steps * args.n_envs % args.batch_size:
                raise ValueError('batch-size must divide n-steps * n-envs')
            model = PPO(SquashedActorCriticPolicy, env, device=args.device, seed=args.seed,
                        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=10,
                        learning_rate=3e-4, gamma=.995, gae_lambda=.95, clip_range=.2,
                        ent_coef=0., vf_coef=.5, max_grad_norm=.5, target_kl=.02,
                        policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]),
                                       'activation_fn': torch.nn.Tanh, 'log_std_init': -2.}, verbose=1)
        model.set_logger(configure(str(output / f'log_{time.time_ns()}'), ['stdout', 'csv']))
        callback = TrainingCallback(output, config, args.eval_every, args.eval_episodes,
                                    args.checkpoint_every, args.curriculum_steps)
        status = 'running'
        model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=not bool(args.resume))
        status = 'completed'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted: saving current policy and optimizer.', flush=True)
    except Exception:
        status = 'failed'
        raise
    finally:
        if model is not None:
            model.save(output / ('final_model' if status == 'completed' else 'interrupted_model'))
        env.close()
        summary = {'status': status, 'elapsed_s': time.perf_counter() - started,
                   'timesteps': model.num_timesteps if model is not None else 0}
        (output / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved model and configuration in {output.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=3_000_000, help='additional transitions; complete rollout is rounded up')
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--backend', choices=['dummy', 'subproc', 'multibody'], default='multibody')
    parser.add_argument('--n-steps', type=int, default=256, help='per environment, per PPO rollout')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', default='runs/hover')
    parser.add_argument('--config', help='JSON containing QuadConfig fields')
    parser.add_argument('--resume', help='saved SB3 .zip; includes optimizer state')
    parser.add_argument('--eval-every', type=int, default=50_000)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--checkpoint-every', type=int, default=100_000)
    parser.add_argument('--curriculum-steps', type=int, default=1_000_000, help='absolute transitions to full difficulty, 0 disables ramp')
    train(parser.parse_args())


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
```

### `quad_kpi.py`

```python
"""KPIs computed from unclipped SI telemetry; no observation reconstruction."""
import math
import numpy as np


def episode_kpis(samples, rewards, config):
    if not samples:
        raise ValueError('at least one telemetry sample required')
    dt, n = config.control_dt, len(samples)
    d = np.array([s['dist'] for s in samples])
    pos = np.array([s['position'] for s in samples])
    actions = np.array([s['action'] for s in samples])
    hover = np.array([s['hover'] for s in samples], dtype=bool)
    hold = math.ceil(config.success_hold_s / dt)
    streak = longest = 0
    settling = None
    for i, valid in enumerate(hover):
        streak = streak + 1 if valid else 0
        longest = max(longest, streak)
        if streak >= hold and settling is None:
            settling = (i - hold + 2) * dt  # telemetry at t=dt, not t=0
    last_n = min(n, math.ceil(5 / dt))
    # Terminal stability is null for failed/short episodes; do not call crashes steady state.
    survived = samples[-1]['termination'] == 'timeout'
    tail_error = float(np.mean(d[-last_n:]))
    thrust = np.array([s['thrusts'] for s in samples])
    first_reach = np.flatnonzero(d <= config.hover_radius)
    excursion = float(np.max(d[first_reach[0]:])) if len(first_reach) else None
    delta_action = np.diff(np.vstack((np.zeros((1, 4)), actions)), axis=0)
    return {
        'total_reward': float(sum(rewards)), 'episode_length': n, 'duration_s': n * dt,
        'termination': samples[-1]['termination'], 'success': bool(samples[-1]['is_success'] and survived),
        'hover_time_s': float(np.sum(hover) * dt), 'hover_fraction': float(np.mean(hover)),
        'longest_hover_s': longest * dt, 'settling_time_s': settling,
        'position_rmse_m': float(np.sqrt(np.mean(d ** 2))),
        'axis_rmse_m': np.sqrt(np.mean((pos - np.array(config.target)) ** 2, axis=0)).tolist(),
        'p95_error_m': float(np.quantile(d, .95)), 'max_error_m': float(np.max(d)),
        'tail_error_m': tail_error,
        'steady_state_error_m': tail_error if survived and n * dt >= 5 else None,
        'post_capture_max_error_m': excursion, 'overshoot_m': excursion,  # legacy dashboard alias
        'max_tilt_deg': float(np.degrees(max(s['tilt'] for s in samples))),
        'mean_tilt_deg': float(np.degrees(np.mean([s['tilt'] for s in samples]))),
        'yaw_rmse_deg': float(np.degrees(np.sqrt(np.mean([s['yaw'] ** 2 for s in samples])))),
        'mean_speed_ms': float(np.mean([s['speed'] for s in samples])),
        'mean_ang_speed_rads': float(np.mean([s['angular_speed'] for s in samples])),
        'ctrl_effort': float(np.mean(np.sum(actions ** 2, axis=1))),
        'action_slew_rms_per_s': float(np.sqrt(np.mean((delta_action / dt) ** 2))),
        'saturation_fraction': float(np.mean(np.abs(actions) >= .98)),
        'thrust_impulse_ns': float(np.sum(thrust) * dt),
        # Proxy only: F^(3/2) tracks ideal induced power; no electrical energy claim.
        'induced_power_proxy_integral': float(np.sum(thrust ** 1.5) * dt),
        'dist_to_target': d.tolist(), 'pos_trajectory': pos.tolist(),
        'time_s': ((np.arange(n) + 1) * dt).tolist(),
    }


def aggregate(episodes):
    if not episodes:
        raise ValueError('episodes must not be empty')
    agg = {}
    keys = [k for k, v in episodes[0].items() if k != 'seed'
            and isinstance(v, (int, float)) and not isinstance(v, bool)]
    # Include nullable fields even if the first episode failed to achieve them.
    keys += ['settling_time_s', 'steady_state_error_m', 'post_capture_max_error_m', 'overshoot_m']
    for key in set(keys):
        vals = [ep[key] for ep in episodes if ep[key] is not None]
        for label, fn in [('mean', np.mean), ('std', np.std), ('min', np.min), ('max', np.max)]:
            agg[f'{key}_{label}'] = float(fn(vals)) if vals else None
        agg[f'{key}_count'] = len(vals)
    count = len(episodes)
    successes = sum(ep['success'] for ep in episodes)
    rate = successes / count
    agg['success_rate'] = rate
    # Wilson 95% binomial interval, meaningful even at 0/n and n/n.
    z = 1.959963984540054
    denom = 1 + z * z / count
    centre = (rate + z * z / (2 * count)) / denom
    radius = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count ** 2)) / denom
    agg['success_ci95'] = [max(0., centre - radius), min(1., centre + radius)]
    for reason in ('timeout', 'flip', 'collision', 'out_of_bounds'):
        agg[f'{reason}_rate'] = sum(ep['termination'] == reason for ep in episodes) / count
    agg['survival_rate'] = agg['timeout_rate']
    agg['settling_time_s_success'] = sum(ep['settling_time_s'] is not None for ep in episodes) / count
    return agg
```

### `eval_quad.py`

```python
"""Reproducible held-out evaluation and standalone JSON telemetry export."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from stable_baselines3 import PPO
from quad_env import QuadConfig, QuadcopterEnv
from quad_kpi import aggregate, episode_kpis


def load_config(model_path):
    path = Path(model_path)
    if path.suffix == '.pth':
        raise ValueError('Legacy .pth models use a different observation/dynamics. Retrain to .zip.')
    cfg_path = path.parent / 'config.json'
    if not cfg_path.is_file():
        raise FileNotFoundError(f'Missing checkpoint configuration: {cfg_path}')
    data = json.loads(cfg_path.read_text(encoding='utf-8'))
    if data.get('observation_version') != QuadcopterEnv.observation_version:
        raise ValueError('Incompatible observation schema')
    return QuadConfig.from_dict(data['environment'])


def run_episode(env, model=None, seed=10000, deterministic=True, slow=0, reset_options=None):
    obs, _ = env.reset(seed=seed, options=reset_options)
    samples, rewards = [], []
    while True:
        action = np.zeros(4) if model is None else model.predict(obs, deterministic=deterministic)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        samples.append(info)
        rewards.append(reward)
        if env.render_mode:
            env.render()
        if slow > 0:
            time.sleep(slow)
        if terminated or truncated:
            break
    result = episode_kpis(samples, rewards, env.config)
    result['seed'] = seed
    return result


def evaluate(model, config, episodes=20, seed=10000, render=False, slow=0, deterministic=True):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    env = QuadcopterEnv(render=render, config=config)
    try:
        results = [run_episode(env, model, seed + i, deterministic, slow) for i in range(episodes)]
    finally:
        env.close()
    return {'schema_version': 2, 'n_episodes': episodes, 'control_dt': config.control_dt,
            'training_timesteps': getattr(model, 'num_timesteps', 0),
            'environment': config.to_dict(), 'aggregate': aggregate(results), 'episodes': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='runs/hover/best_model.zip')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20000)  # validation uses 10000; test uses 20000
    parser.add_argument('--out', default='eval_results_v2.json')
    parser.add_argument('--scenario', choices=['nominal', 'randomized', 'stress'], default='randomized')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--slow', type=float, default=0)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--baseline', action='store_true', help='zero-action open-loop reference')
    args = parser.parse_args()
    config = QuadConfig() if args.baseline else load_config(args.model)
    config = replace(config, curriculum=1., randomize=args.scenario != 'nominal',
                     wind_std=2.0 if args.scenario == 'stress' else config.wind_std,
                     sensor_noise=.01 if args.scenario == 'stress' else config.sensor_noise)
    model = None if args.baseline else PPO.load(args.model, device='cpu')
    result = evaluate(model, config, args.episodes, args.seed, args.render, args.slow, not args.stochastic)
    result.update(model='zero-action baseline' if args.baseline else args.model,
                  scenario=args.scenario, deterministic=not args.stochastic, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    a = result['aggregate']
    print(f"Success={a['success_rate']:.1%}; survival={a['survival_rate']:.1%}; "
          f"RMSE={a['position_rmse_m_mean']:.3f} m; settling={a['settling_time_s_mean']} s")
    print(f'Results: {out.resolve()}')


if __name__ == '__main__':
    main()
```

### `test_quad.py`

```python
"""Interactive replay using the same policy loader and KPIs as evaluation."""
from eval_quad import main

if __name__ == '__main__':
    import sys
    if '--render' not in sys.argv:
        sys.argv.append('--render')
    if '--slow' not in sys.argv:
        sys.argv.extend(['--slow', '0.02'])
    main()
```

### `benchmark_quad.py`

```python
"""Compare physics throughput under the same seeded zero-action workload."""
import argparse
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import statistics
import time
import numpy as np
from quad_env import QuadConfig
from quad_vec_env import make_vec_env


def benchmark(backend, n_envs, steps, repeats):
    rates, startups = [], []
    for repeat in range(repeats):
        start = time.perf_counter()
        env = make_vec_env(n_envs, backend, replace(QuadConfig(), randomize=False, curriculum=0.), 42)
        try:
            env.reset()
            startups.append(time.perf_counter() - start)
            actions = np.zeros((n_envs, 4), dtype=np.float32)
            for _ in range(20):
                env.step(actions)
            start = time.perf_counter()
            for _ in range(steps):
                env.step(actions)
            rates.append(steps * n_envs / (time.perf_counter() - start))
        finally:
            env.close()
    return {'backend': backend, 'n_envs': n_envs, 'transitions_per_s_median': statistics.median(rates),
            'transitions_per_s_runs': rates, 'startup_s_runs': startups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-envs', type=int, nargs='+', default=[1, 4, 8])
    parser.add_argument('--backends', nargs='+', choices=['dummy', 'multibody', 'subproc'], default=['dummy', 'multibody', 'subproc'])
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', default='benchmark_results.json')
    args = parser.parse_args()
    if min(args.n_envs + [args.steps, args.repeats]) < 1:
        raise ValueError('all counts must be positive')
    results = []
    for backend in args.backends:
        for n_envs in args.n_envs:
            row = benchmark(backend, n_envs, args.steps, args.repeats)
            results.append(row)
            print(f"{backend:10} n={n_envs:2}: {row['transitions_per_s_median']:.0f} transitions/s", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'steps': args.steps, 'repeats': args.repeats, 'results': results}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
```

### `quadcopter_kpi_dashboard.html`

```html
<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Falco · Valutazione hovering</title>
<style>
:root{font-family:system-ui,sans-serif;color:#142234;background:#edf2f7}body{max-width:1200px;margin:32px auto;padding:0 24px}h1{font-size:30px;margin-bottom:6px}.muted{color:#52657c}input,select{font:inherit;padding:10px;border:1px solid #bccbda;border-radius:6px;background:white}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin:24px 0}.card,section{background:white;border-radius:12px;padding:20px;border:1px solid #d8e1ea}.card strong{display:block;font-size:26px;margin-top:8px}.charts{display:grid;grid-template-columns:1fr 1fr;gap:16px}canvas{width:100%;height:280px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:10px;border-bottom:1px solid #e1e7ef}.table-wrap{overflow:auto;margin-top:20px}.pass{color:#147452}.fail{color:#a84037}#error{color:#a84037}#details{margin:14px 0;white-space:pre-wrap}@media(max-width:720px){.charts{grid-template-columns:1fr}body{padding:0 12px}}
</style>
</head>
<body>
<p class="muted">FALCO / REINFORCEMENT LEARNING</p>
<h1>Quanto è stabile l’hovering?</h1>
<p class="muted">Il successo richiede un episodio completo e hovering stabile negli ultimi secondi. La sopravvivenza è misurata separatamente.</p>
<label for="file">Carica un risultato JSON v2</label> <input id="file" type="file" accept=".json">
<p id="error" role="alert"></p><p id="details" class="muted"></p>
<div id="dashboard" hidden>
<div class="cards" id="cards"></div>
<div class="charts">
<section><h2>Errore di posizione</h2><p class="muted">Una linea per episodio; ogni linea termina alla fine della sua simulazione.</p><canvas id="distance" role="img" aria-label="Errore in metri nel tempo"></canvas></section>
<section><h2>Tempo in hovering</h2><p class="muted">Posizione, velocità, inclinazione e velocità angolare devono rispettare tutte le soglie.</p><canvas id="hover" role="img" aria-label="Secondi di hovering per episodio"></canvas></section>
</div>
<section class="table-wrap"><h2>Risultati per episodio</h2><table><thead><tr><th>Seed</th><th>Esito</th><th>Termine</th><th>RMSE m</th><th>Hover s</th><th>Cattura s</th><th>Errore finale m</th><th>Saturazione</th></tr></thead><tbody id="rows"></tbody></table></section>
</div>
<script>
'use strict';
let current = null;
const $ = id => document.getElementById(id);
const fmt = (v, n=2) => v == null ? '—' : Number(v).toFixed(n);
const colors = ['#197eaa','#159572','#b46b20','#a14468','#745bc0','#475a71'];
function card(label,value){const item=document.createElement('div');item.className='card';const small=document.createElement('span');small.textContent=label;const strong=document.createElement('strong');strong.textContent=value;item.append(small,strong);$('cards').append(item)}
function axes(canvas,xmax,ymax,xlabel,ylabel){
 const ratio=window.devicePixelRatio||1,w=canvas.clientWidth,h=280;canvas.width=w*ratio;canvas.height=h*ratio;
 const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);const left=52,top=14,right=w-14,bottom=h-44;
 const x=v=>left+v/xmax*(right-left),y=v=>bottom-v/ymax*(bottom-top);
 ctx.font='12px system-ui';ctx.fillStyle='#52657c';ctx.strokeStyle='#d8e1ea';
 for(let i=0;i<=4;i++){const v=ymax*i/4;ctx.beginPath();ctx.moveTo(left,y(v));ctx.lineTo(right,y(v));ctx.stroke();ctx.fillText(fmt(v,1),2,y(v)+4);ctx.fillText(fmt(xmax*i/4,1),x(xmax*i/4)-8,bottom+20)}
 ctx.fillText(xlabel,(w-120)/2,bottom+38);ctx.fillText(ylabel,left,top+8);return {ctx,x,y};
}
function draw(data){
 const eps=data.episodes,dt=data.control_dt;
 const xmax=Math.max(...eps.map(e=>e.duration_s),dt);let ymax=.3;
 eps.forEach(e=>e.dist_to_target.forEach(v=>{ymax=Math.max(ymax,v)}));
 let {ctx,x,y}=axes($('distance'),xmax,ymax*1.1,'Tempo (s)','Errore (m)');
 eps.forEach((e,k)=>{ctx.strokeStyle=colors[k%colors.length];ctx.globalAlpha=.7;ctx.lineWidth=1.5;ctx.beginPath();e.dist_to_target.forEach((d,i)=>{const t=e.time_s?.[i]??(i+1)*dt;if(i===0)ctx.moveTo(x(t),y(d));else ctx.lineTo(x(t),y(d))});ctx.stroke()});ctx.globalAlpha=1;
 ({ctx,x,y}=axes($('hover'),Math.max(1,eps.length),Math.max(...eps.map(e=>e.duration_s),dt),'Episodio','Hover (s)'));
 const width=($('hover').clientWidth-66)/eps.length*.7;
 eps.forEach((e,i)=>{ctx.fillStyle=e.success?'#159572':'#b46b20';ctx.fillRect(x(i+.15),y(e.hover_time_s),width,y(0)-y(e.hover_time_s))});
}
function render(data){
 if(data.schema_version!==2)throw Error('I risultati storici v1 usano una diversa definizione di successo. Esegui eval_quad.py per creare un JSON v2.');
 if(!Array.isArray(data.episodes)||!data.episodes.length||!data.aggregate||!(data.control_dt>0))throw Error('Struttura JSON incompleta');
 current=data;$('dashboard').hidden=false;$('cards').replaceChildren();$('rows').replaceChildren();
 const a=data.aggregate,c=data.environment;
 $('details').textContent=`${data.model??'Policy'} · ${data.scenario??'validazione'} · ${data.episodes.length} episodi · dt ${data.control_dt} s\nHover: errore ≤ ${c.hover_radius} m, velocità ≤ ${c.hover_speed} m/s, tilt ≤ ${c.hover_tilt_deg}°, rate ≤ ${c.hover_angular_speed} rad/s. Successo: hold finale ≥ ${c.success_hold_s} s.`;
 card('Successo stabile',fmt(a.success_rate*100,1)+'%');card('Sopravvivenza',fmt(a.survival_rate*100,1)+'%');
 card('IC 95% successo',a.success_ci95.map(v=>fmt(v*100,1)+'%').join(' – '));card('RMSE posizione',fmt(a.position_rmse_m_mean,3)+' m');
 card('Tempo hovering',fmt(a.hover_time_s_mean,1)+' s');card('Cattura (solo raggiunta)',fmt(a.settling_time_s_mean)+' s');
 card('Errore P95',fmt(a.p95_error_m_mean,3)+' m');card('Saturazione motori',fmt(a.saturation_fraction_mean*100,1)+'%');
 data.episodes.forEach(e=>{const row=document.createElement('tr');const vals=[e.seed,e.success?'successo':'fallimento',e.termination,fmt(e.position_rmse_m,3),fmt(e.hover_time_s,1),fmt(e.settling_time_s),fmt(e.tail_error_m,3),fmt(e.saturation_fraction*100,1)+'%'];vals.forEach((v,i)=>{const cell=document.createElement('td');cell.textContent=String(v);if(i===1)cell.className=e.success?'pass':'fail';row.append(cell)});$('rows').append(row)});
 draw(data);
}
$('file').addEventListener('change',async event=>{try{const file=event.target.files[0];if(!file)return;render(JSON.parse(await file.text()));$('error').textContent=''}catch(error){$('error').textContent=error.message}});
window.addEventListener('resize',()=>{if(current)draw(current)});
</script>
</body></html>
```

### `configs/hover.json`

```json
{
  "mass": 4.0,
  "arm_length": 0.15,
  "inertia": [0.02095, 0.02725, 0.045],
  "kf": 6.11e-8,
  "km": 1.5e-9,
  "max_thrust": 30.0,
  "motor_tau": 0.04,
  "physics_dt": 0.004,
  "control_dt": 0.02,
  "episode_seconds": 15.0,
  "target": [0.0, 0.0, 3.0],
  "randomize": true,
  "wind_std": 0.8,
  "sensor_noise": 0.0,
  "ground_effect": false
}
```

### `requirements.txt`

```text
numpy>=1.26,<2
gymnasium>=1.0,<2
pybullet==3.2.7
torch>=2.3,<3
stable-baselines3>=2.7,<3
pytest>=8,<10
```

### `requirements-lock.txt`

```text
cloudpickle==3.1.2
colorama==0.4.6
Farama-Notifications==0.0.6
filelock==4.0.12
fsspec==2026.9.0
gymnasium==1.4.0
iniconfig==2.3.0
Jinja2==3.1.6
MarkupSafe==3.0.4
mpmath==1.3.0
networkx==3.7
numpy==1.26.4
packaging==26.3
pluggy==1.6.0
pybullet==3.2.7
Pygments==2.21.0
pytest==9.1.1
setuptools==84.0.0
stable_baselines3==2.9.0
sympy==1.14.0
torch==2.14.1
typing_extensions==4.16.0
```

### `.gitignore`

```text
.venv/
__pycache__/
.pytest_cache/
runs/
*.pyc
```

### `pytest.ini`

```text
[pytest]
testpaths = tests
```

### `tests/test_physics.py`

```python
from dataclasses import replace
import numpy as np
import pybullet as p
import pytest
from gymnasium.utils.env_checker import check_env
from quad_env import QuadConfig, QuadcopterEnv


@pytest.fixture
def env():
    instance = QuadcopterEnv(config=replace(QuadConfig(), randomize=False, wind_std=0))
    yield instance
    instance.close()


def exact_reset(env, **kwargs):
    options = dict(position=[0, 0, 3], euler=[0, 0, 0], velocity=[0, 0, 0], body_rates=[0, 0, 0])
    options.update(kwargs)
    return env.reset(seed=123, options=options)


def test_gymnasium_contract(env):
    check_env(env, skip_render_check=True)


def test_nominal_hover_balances_weight(env):
    exact_reset(env)
    for _ in range(100):
        _, _, terminated, _, info = env.step(np.zeros(4))
        assert not terminated
    np.testing.assert_allclose(info['position'], [0, 0, 3], atol=1e-8)
    np.testing.assert_allclose(info['velocity'], [0, 0, 0], atol=1e-8)
    assert abs(np.sum(info['thrusts']) - env.config.mass * env.config.gravity) < 1e-10


def test_free_fall_and_motor_response(env):
    exact_reset(env)
    env.omega[:] = 0
    _, _, _, _, info = env.step(-np.ones(4))
    assert info['velocity'][2] == pytest.approx(-9.81 * env.Ts, abs=2e-4)
    assert info['position'][2] < 3
    exact_reset(env)
    initial = env.omega.copy()
    env.step(np.ones(4))
    expected = env.max_omega + (initial - env.max_omega) * np.exp(-env.Ts / env.config.motor_tau)
    np.testing.assert_allclose(env.omega, expected, rtol=1e-12)


def test_rotor_moment_signs(env):
    exact_reset(env)
    action = np.zeros(4)
    action[0] = .1
    _, _, _, _, info = env.step(action)
    assert info['body_rates'][0] > 0  # rotor (+x,+y): y*F -> +roll
    assert info['body_rates'][1] < 0  # -x*F -> -pitch
    assert info['body_rates'][2] < 0  # negative spin sign


def test_body_world_rates_and_tilt(env):
    exact_reset(env, euler=[.2, .3, 1.2], body_rates=[.1, -.2, .3])
    np.testing.assert_allclose(env.body_rates, [.1, -.2, .3], atol=1e-12)
    np.testing.assert_allclose(env.rotation.T @ env.rotation, np.eye(3), atol=1e-12)
    assert env.tilt == pytest.approx(np.arccos(np.cos(.2) * np.cos(.3)))


def test_seed_and_client_isolation(env):
    other = QuadcopterEnv()
    try:
        obs1, _ = other.reset(seed=987)
        states1 = [other.step(np.zeros(4))[0] for _ in range(3)]
        obs2, _ = other.reset(seed=987)
        np.testing.assert_array_equal(obs1, obs2)
        for expected in states1:
            np.testing.assert_array_equal(expected, other.step(np.zeros(4))[0])
        exact_reset(env)
        before = other.position.copy()
        env.step(np.ones(4))
        after = np.array(p.getBasePositionAndOrientation(other.drone, physicsClientId=other.client)[0])
        np.testing.assert_array_equal(before, after)
        env.close()
        other.step(np.zeros(4))
    finally:
        other.close()


def test_invalid_actions_and_config(env):
    exact_reset(env)
    for action in ([0, 0], [0, 0, np.nan, 0], [0, 0, np.inf, 0]):
        with pytest.raises(ValueError):
            env.step(action)
    with pytest.raises(ValueError):
        QuadConfig(control_dt=.019)
    with pytest.raises(ValueError):
        QuadConfig(inertia=(1, 1, 3))


def test_truncation_distinct_from_collision():
    c = replace(QuadConfig(), randomize=False, wind_std=0, episode_seconds=.06, success_hold_s=.04)
    env = QuadcopterEnv(config=c)
    try:
        exact_reset(env)
        for _ in range(3):
            _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert not terminated and truncated and info['is_success']
        with pytest.raises(RuntimeError):
            env.step(np.zeros(4))
        exact_reset(env, position=[0, 0, .045])
        _, _, terminated, truncated, info = env.step(-np.ones(4))
        assert terminated and not truncated
        assert info['termination'] == 'collision' and not info['is_success']
    finally:
        env.close()
```

### `tests/test_vector_training_kpi.py`

```python
from dataclasses import replace
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from quad_env import QuadConfig, QuadcopterEnv
from quad_kpi import episode_kpis, aggregate
from quad_policy import SquashedActorCriticPolicy
from quad_vec_env import MultiBodyVecEnv, make_vec_env


def test_shared_world_matches_independent():
    c = replace(QuadConfig(), randomize=False, curriculum=.1, wind_std=0)
    shared = MultiBodyVecEnv(2, c)
    single = [QuadcopterEnv(config=c) for _ in range(2)]
    try:
        shared.seed(123)
        observations = shared.reset()
        for i, env in enumerate(single):
            np.testing.assert_allclose(observations[i], env.reset(seed=123 + i)[0], atol=1e-6)
        for _ in range(10):
            actions = np.array([[.01, -.01, .01, -.01], [0, 0, 0, 0]])
            actual, rewards, dones, _ = shared.step(actions)
            for i, env in enumerate(single):
                expected, reward, terminated, truncated, _ = env.step(actions[i])
                np.testing.assert_allclose(actual[i], expected, atol=1e-6)
                assert rewards[i] == pytest.approx(reward, abs=1e-7)
                assert dones[i] == (terminated or truncated)
    finally:
        shared.close()
        for env in single:
            env.close()


def test_shared_world_terminal_observation_and_local_reset():
    c = replace(QuadConfig(), randomize=False, wind_std=0, curriculum=0., episode_seconds=.06, success_hold_s=.04)
    env = MultiBodyVecEnv(2, c)
    try:
        env.reset()
        env.env_method('reset', options={'position': [0, 0, .045]}, indices=0)
        obs, _, done, infos = env.step(np.zeros((2, 4)))
        assert done.tolist() == [True, False]
        assert not infos[0]['TimeLimit.truncated']
        assert infos[0]['terminal_observation'][2] > .9
        assert abs(obs[0, 2]) < .1
        assert env.envs[1].timesteps == 1
        env.step(np.zeros((2, 4)))
        _, _, done, infos = env.step(np.zeros((2, 4)))
        assert done[1] and infos[1]['TimeLimit.truncated']
    finally:
        env.close()


@pytest.mark.parametrize('backend', ['dummy', 'multibody', 'subproc'])
def test_backend_reset_step(backend):
    env = make_vec_env(2, backend, replace(QuadConfig(), randomize=False, curriculum=0), 12)
    try:
        assert env.reset().shape == (2, 26)
        obs, rewards, done, infos = env.step(np.zeros((2, 4)))
        assert obs.shape == (2, 26) and rewards.shape == (2,)
        assert not done.any()
    finally:
        env.close()


def test_squashed_log_prob_and_optimizer_checkpoint(tmp_path):
    torch.set_num_threads(1)
    env = make_vec_env(2, 'multibody', replace(QuadConfig(), randomize=False, curriculum=0), 42)
    try:
        model = PPO(SquashedActorCriticPolicy, env, n_steps=16, batch_size=16, n_epochs=2,
                    policy_kwargs={'log_std_init': -2.}, seed=42)
        obs = torch.as_tensor(env.reset())
        with torch.no_grad():
            actions, _, logp = model.policy(obs)
            _, evaluated, _ = model.policy.evaluate_actions(obs, actions)
        assert torch.all(torch.abs(actions) < 1)
        torch.testing.assert_close(logp, evaluated, atol=1e-4, rtol=1e-4)
        optimizer_ids = {id(v) for group in model.policy.optimizer.param_groups for v in group['params']}
        assert id(model.policy.log_std) in optimizer_ids
        before = model.policy.log_std.detach().clone()
        model.learn(64)
        assert not torch.equal(before, model.policy.log_std)
        path = tmp_path / 'policy.zip'
        model.save(path)
        reloaded = PPO.load(path, env=env)
        same_obs = env.reset()
        np.testing.assert_array_equal(model.predict(same_obs, deterministic=True)[0],
                                      reloaded.predict(same_obs, deterministic=True)[0])
        assert reloaded.policy.optimizer.state_dict()['state']
    finally:
        env.close()


def synthetic_sample(c, hover, termination=None, success=False):
    return {'dist': .1 if hover else 1., 'position': np.array([0., 0., 3.]),
            'action': np.zeros(4), 'hover': hover, 'termination': termination,
            'is_success': success, 'thrusts': np.full(4, 9.81), 'tilt': 0., 'yaw': 0.,
            'speed': 0., 'angular_speed': 0.}


def test_kpi_hold_last_window_and_survival_is_not_success():
    c = replace(QuadConfig(), episode_seconds=1., success_hold_s=.04)
    samples = [synthetic_sample(c, False), synthetic_sample(c, True),
               synthetic_sample(c, True, 'timeout', True)]
    kpi = episode_kpis(samples, [0, 0, 0], c)
    assert kpi['settling_time_s'] == pytest.approx(.04)  # final valid window included
    assert kpi['hover_time_s'] == pytest.approx(.04)
    assert kpi['steady_state_error_m'] is None
    failed_hover = episode_kpis([synthetic_sample(c, False, 'timeout')], [0], c)
    a = aggregate([failed_hover])
    assert a['survival_rate'] == 1 and a['success_rate'] == 0
    assert a['settling_time_s_mean'] is None
    assert a['success_ci95'][0] == 0
```

### `tests/test_dashboard.cjs`

```text
// Offline DOM/canvas smoke test with real evaluator JSON; no browser packages required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
class Element {
  constructor() { this.children = []; this.clientWidth = 500; this.hidden = true; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = [...items]; }
  addEventListener() {}
  getContext() { return new Proxy({}, {get: (_, key) => () => {}}); }
}
const elements = new Map();
const document = {
  getElementById(id) { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); },
  createElement() { return new Element(); }
};
const context = vm.createContext({document, window: {devicePixelRatio: 1, addEventListener() {}}});
const html = fs.readFileSync(path.join(root, 'quadcopter_kpi_dashboard.html'), 'utf8');
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], context);
assert.throws(() => context.render({schema_version: 1}), /v1/);
const result = JSON.parse(fs.readFileSync(path.join(root, 'validation/pilot_randomized_eval.json'), 'utf8'));
context.render(result);
assert.equal(elements.get('dashboard').hidden, false);
assert.equal(elements.get('cards').children.length, 8);
assert.equal(elements.get('rows').children.length, result.n_episodes);
assert.equal(elements.get('cards').children[0].children[1].textContent, '100.0%');
// Reupload must replace previous content instead of duplicating tables or cards.
context.render(result);
assert.equal(elements.get('cards').children.length, 8);
assert.equal(elements.get('rows').children.length, result.n_episodes);
assert.ok(elements.get('details').textContent.includes('Hover:'));
console.log('Dashboard: v2 rendering, v1 rejection and reupload passed.');
```

### `README.md`

````markdown
# FALCO — Hovering con Reinforcement Learning

Simulatore Gymnasium/PyBullet con PPO, dinamica dei motori, drag, vento e domain randomization. Controllo a 50 Hz e fisica a 250 Hz. Il drone deve acquisire e mantenere il punto `[0, 0, 3]` m partendo già in volo: il decollo non fa parte di questo task.

Il [report dettagliato](docs/REPORT.md) descrive gli errori originali, la fisica, il training, i KPI, i risultati misurati e include il codice delle implementazioni. Le versioni originali sono conservate in `legacy/`. I vecchi `.pth` e `eval_results.json` appartengono alla precedente dinamica e non sono compatibili con la nuova policy.

## 1. Preparare l’ambiente

In questa cartella è già disponibile `.venv`, con dipendenze installate e verificate. Da PowerShell usa direttamente il suo interprete, senza attivazione:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Per una nuova installazione su Windows usa CPython 3.12 a 64 bit, con launcher `py` disponibile:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` riproduce le versioni verificate su Windows/CPython 3.12. `requirements.txt` contiene i vincoli più generali. NumPy è limitato a `<2` per compatibilità con la wheel PyBullet. Il Python MSYS presente nel PATH della macchina non è l’interprete usato per le verifiche.

## 2. Confrontare le modalità di simulazione

```powershell
.\.venv\Scripts\python.exe benchmark_quad.py --n-envs 1 4 8 --steps 300 --repeats 3
```

`dummy`: ambienti indipendenti, esecuzione seriale. `subproc`: un processo e un mondo per ambiente, con `spawn` su Windows. `multibody`: più corpi indipendenti nello stesso mondo, cinque passi fisici condivisi per ogni azione; collisioni tra droni disabilitate. Tutti raccolgono esperienze per **una sola policy condivisa**. Il benchmark misura la simulazione con comandi prefissati; i tempi del training includono anche rete, ottimizzatore e validazione.

## 3. Avviare il training

```powershell
.\.venv\Scripts\python.exe RL_code_quadcopt.py --timesteps 3000000 --n-envs 8 --backend subproc --out runs/hover
```

Per usare più droni nello stesso mondo sostituisci `--backend subproc` con `--backend multibody`. Usa cartelle di output nuove per esperimenti nuovi. Con i valori predefiniti un rollout contiene `8 * 256 = 2048` transizioni; il totale richiesto viene arrotondato a rollout completi.

Il curriculum cresce fino alla difficoltà completa a un milione di transizioni. `--curriculum-steps 0` avvia direttamente il task completo. Il learning rate è costante a `3e-4`; il KL può interrompere anticipatamente gli aggiornamenti PPO. Per modificare massa, inerzia, frequenze, vento o target usa `--config configs/hover.json` dopo aver aggiornato il JSON. Le dimensioni geometriche del telaio si modificano in `quadrotor.urdf`.

## 4. Salvare e riprendere il modello

Il salvataggio è automatico nella cartella scelta:

| File | Contenuto |
| --- | --- |
| `best_model.zip` | Migliore policy sui seed di validazione: successo, poi sopravvivenza, poi RMSE |
| `final_model.zip` | Policy e ottimizzatore a fine training |
| `checkpoint_<passi>.zip` | Salvataggio ogni 100.000 transizioni circa |
| `interrupted_model.zip` | Stato salvato dopo Ctrl+C o un errore durante il training |
| `config.json` | Parametri fisici, versione osservazione, argomenti e versioni librerie |
| `best_metrics.json` / `last_validation.json` | KPI di validazione |
| `log_*/progress.csv` | Metriche PPO, curriculum e validazione |
| `episodes_*.monitor.csv` | Reward e durata dei singoli episodi |

```powershell
.\.venv\Scripts\python.exe RL_code_quadcopt.py --resume runs/hover/final_model.zip --timesteps 1000000 --n-envs 8 --backend subproc --out runs/hover
```

`--timesteps` indica transizioni **aggiuntive**. La ripresa conserva rete, ottimizzatore e contatore; ricrea gli ambienti e non riprende esattamente lo stato dei droni o del generatore casuale. Conserva la cartella insieme al modello, soprattutto `config.json`. Non serve un file VecNormalize: le osservazioni hanno scaling fisico fisso.

## 5. Valutare sui seed di test

```powershell
.\.venv\Scripts\python.exe eval_quad.py --model runs/hover/best_model.zip --episodes 100 --seed 20000 --scenario nominal --out validation/hover_nominal.json
.\.venv\Scripts\python.exe eval_quad.py --model runs/hover/best_model.zip --episodes 100 --seed 20000 --scenario randomized --out validation/hover_randomized.json
.\.venv\Scripts\python.exe eval_quad.py --model runs/hover/best_model.zip --episodes 100 --seed 20000 --scenario stress --out validation/hover_stress.json
```

La validazione durante il training usa seed da 10.000; il test da 20.000. `nominal` mantiene partenze perturbate ma disattiva randomizzazione fisica e vento. `randomized` varia fisica e vento. `stress` aggiunge vento di 2 m/s e rumore sensoriale. Per il riferimento senza feedback usa `--baseline` al posto di `--model ...`.

Apri `quadcopter_kpi_dashboard.html` e carica uno dei JSON v2: funziona offline. Il successo richiede un episodio completo e gli ultimi 2 s con errore ≤ 0,3 m, velocità ≤ 0,3 m/s, tilt ≤ 10° e velocità angolare ≤ 0,5 rad/s. Sopravvivere senza raggiungere questi criteri non è successo.

## 6. Guardare la simulazione

```powershell
.\.venv\Scripts\python.exe test_quad.py --model runs/hover/best_model.zip --episodes 3 --scenario randomized --out validation/replay.json
```

La finestra PyBullet mostra il drone e la camera lo segue. `--slow 0` rimuove la pausa; `--stochastic` campiona la policy. Il rendering richiede un desktop locale. Le verifiche automatiche sono state eseguite senza GUI.

## Struttura

`quad_env.py`: fisica e ambiente; `quad_policy.py`: unica definizione della policy; `quad_vec_env.py`: tre backend; `RL_code_quadcopt.py`: training; `quad_kpi.py`: KPI; `eval_quad.py`: valutazione; `test_quad.py`: replay; `benchmark_quad.py`: throughput; `tests/`: regressioni; `validation/`: prove eseguite e risultati.

I pesi in `runs/smoke` e `runs/pilot` sono prove della pipeline, non una policy certificata per il drone reale. Massa, coefficienti aerodinamici e motori richiedono identificazione sperimentale. Il report riporta i risultati effettivi e le limitazioni del modello.

## Modello già addestrato durante questa revisione

`runs/pilot/best_model.zip` è disponibile: training fino a 1.001.472 transizioni. Nei test su 30 episodi per scenario ha ottenuto successo 100% nominale, 100% randomizzato e 93,3% stress, con zero collisioni. Risultati e intervalli di confidenza sono in `validation/pilot_*_eval.json`. Si tratta di un solo seed di training e di simulazione con parametri stimati.

Per guardarlo subito:

```powershell
.\.venv\Scripts\python.exe test_quad.py --model runs/pilot/best_model.zip --episodes 3 --out validation/pilot_replay.json
```
````
