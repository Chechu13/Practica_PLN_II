# Fallback error analysis

> Diagnóstico heurístico. `wrong_local_context` indica que el ID aceptado
> no coincide con el gold anotado; no demuestra que el contexto sea inútil.
> Las rutas web tampoco se consideran correctas sin revisar la evidencia.

## Resumen por versión

| Versión | Categoría | Casos |
|---|---|---:|
| v1 | `correct_abstention` | 7 |
| v1 | `correct_local` | 27 |
| v1 | `local_accept_without_gold` | 1 |
| v1 | `local_to_web` | 10 |
| v1 | `unnecessary_abstention` | 12 |
| v1 | `web_false_accept` | 3 |
| v1 | `web_only_accepted_unverified` | 5 |
| v1 | `wrong_local_context` | 5 |
| v2 | `correct_abstention` | 8 |
| v2 | `correct_local` | 30 |
| v2 | `local_to_web` | 9 |
| v2 | `unnecessary_abstention` | 14 |
| v2 | `web_false_accept` | 2 |
| v2 | `web_only_accepted_unverified` | 4 |
| v2 | `wrong_local_context` | 3 |

## Casos que requieren revisión

### [v2] #304 — unnecessary_abstention

**Pregunta:** Which scientist received the 2022 Nobel Prize in Physiology or Medicine?

**Respuesta esperada:** Svante Pääbo

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c10254` | 0.560478687286377 | 1.1035902500152588 |
| 2 | `c02077` | 0.49928897619247437 | -0.6492223739624023 |
| 3 | `c08511` | 0.5530601739883423 | -2.626512050628662 |
| 4 | `c12391` | 0.49821946024894714 | -3.945432662963867 |
| 5 | `c10346` | 0.516568124294281 | -8.449248313903809 |

### [v1] #61 — local_accept_without_gold

**Pregunta:** Who became prime minister after the 2024 United Kingdom general election?

**Respuesta esperada:** Keir Starmer

**Gold:** `none`

**Decisión:** local / local (score: 0.6228116750717163)

**Evidencia aceptada:**

In February 1974, the British Prime Minister, Edward Heath, advised the Queen to call a general election in the middle of her tour of the Austronesian Pacific Rim, requiring her to fly back to Britain. The election resulted in a hung parliament; Heath's Conservatives were not the largest party, but could stay in office if they formed a coalition with the Liberals. Heath only resigned when discussions on forming a coalition foundered, after which the Queen asked the Leader of the Opposition, Labour's Harold Wilson, to form a government.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c07093` | 0.6228116750717163 | None |
| 2 | `c07714` | 0.543656587600708 | None |
| 3 | `c07092` | 0.5432188510894775 | None |
| 4 | `c09698` | 0.540880560874939 | None |
| 5 | `c01311` | 0.5342178344726562 | None |

### [v2] #61 — unnecessary_abstention

**Pregunta:** Who became prime minister after the 2024 United Kingdom general election?

**Respuesta esperada:** Keir Starmer

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c09698` | 0.540880560874939 | 1.563477873802185 |
| 2 | `c07093` | 0.6228116750717163 | -0.3842400312423706 |
| 3 | `c07714` | 0.543656587600708 | -0.7336188554763794 |
| 4 | `c01311` | 0.5342178344726562 | -1.366021752357483 |
| 5 | `c07092` | 0.5432188510894775 | -9.344646453857422 |

### [v1] #36 — unnecessary_abstention

**Pregunta:** During what period did Sindh's "black power" movement take place?

**Respuesta esperada:** 1960s

**Gold:** `c04989`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

The Siddi are an ethnic group inhabiting India and Pakistan whose members are descended from Bantu peoples from Southeast Africa that were brought to the Indian subcontinent as slaves by Arab and Portuguese merchants. Although it is commonly believed locally that "Siddi" derives from a word meaning "black", the term is actually derived from "Sayyid", the title borne by the captains of the Arab vessels that first brought Siddi settlers to the area. In the Makran strip of the Sindh and Balochistan provinces in southwestern Pakistan, these Bantu descendants are known as the Makrani. There was a brief "Black Power" movement in Sindh in the 1960s and many Siddi are proud of and celebrate their African ancestry.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04989` | 0.5434685945510864 | None |
| 2 | `c04968` | 0.4897458255290985 | None |
| 3 | `c12525` | 0.4558614492416382 | None |
| 4 | `c07652` | 0.4531330466270447 | None |
| 5 | `c18772` | 0.4485885798931122 | None |

### [v2] #36 — unnecessary_abstention

**Pregunta:** During what period did Sindh's "black power" movement take place?

**Respuesta esperada:** 1960s

**Gold:** `c04989`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

The Siddi are an ethnic group inhabiting India and Pakistan whose members are descended from Bantu peoples from Southeast Africa that were brought to the Indian subcontinent as slaves by Arab and Portuguese merchants. Although it is commonly believed locally that "Siddi" derives from a word meaning "black", the term is actually derived from "Sayyid", the title borne by the captains of the Arab vessels that first brought Siddi settlers to the area. In the Makran strip of the Sindh and Balochistan provinces in southwestern Pakistan, these Bantu descendants are known as the Makrani. There was a brief "Black Power" movement in Sindh in the 1960s and many Siddi are proud of and celebrate their African ancestry.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04989` | 0.5434685945510864 | 2.5464959144592285 |
| 2 | `c12525` | 0.4558614492416382 | -3.3809762001037598 |
| 3 | `c07652` | 0.4531330466270447 | -4.923554420471191 |
| 4 | `c04968` | 0.4897458255290985 | -6.07543420791626 |
| 5 | `c18772` | 0.4485885798931122 | -7.274051666259766 |

### [v2] #16 — unnecessary_abstention

**Pregunta:** What game won Game of the Year at The Game Awards 2023?

**Respuesta esperada:** Baldur's Gate 3

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c00310` | 0.4935186803340912 | 1.0457208156585693 |
| 2 | `c03439` | 0.40142542123794556 | -6.532974720001221 |
| 3 | `c03463` | 0.40600135922431946 | -6.985548496246338 |
| 4 | `c03475` | 0.3812744617462158 | -7.879878044128418 |
| 5 | `c00960` | 0.37181293964385986 | -10.918066024780273 |

### [v1] #38 — wrong_local_context

**Pregunta:** At what location did Carl Menger and Friedrich von Wieser influence Hayek?

**Respuesta esperada:** University of Vienna

**Gold:** `c14356`

**Decisión:** local / local (score: 0.8348337411880493)

**Evidencia aceptada:**

Initially sympathetic to Wieser's democratic socialism, Hayek's economic thinking shifted away from socialism and toward the classical liberalism of Carl Menger after reading von Mises' book Socialism. It was sometime after reading Socialism that Hayek began attending von Mises' private seminars, joining several of his university friends, including Fritz Machlup, Alfred Schutz, Felix Kaufmann, and Gottfried Haberler, who were also participating in Hayek's own, more general, private seminar. It was during this time that he also encountered and befriended noted political philosopher Eric Voegelin, with whom he retained a long-standing relationship.

**Contexto gold:**

During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US Federal Reserve.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c14357` | 0.8348337411880493 | None |
| 2 | `c14393` | 0.7993897199630737 | None |
| 3 | `c14356` | 0.7809845209121704 | None |
| 4 | `c14358` | 0.5461061000823975 | None |
| 5 | `c14372` | 0.5199143886566162 | None |

### [v2] #38 — local_to_web

**Pregunta:** At what location did Carl Menger and Friedrich von Wieser influence Hayek?

**Respuesta esperada:** University of Vienna

**Gold:** `c14356`

**Decisión:** web / web (score: 0.5844365954399109)

**Evidencia aceptada:**

Source: Friedrich von Wieser - Wikipedia
Friedrich von Wieser (German: [fɔn ˈviːzɐ]; 10 July 1851 – 22 July 1926) was an Austrian economist. [1] Born in Vienna, the son of Privy Councillor Leopold von Wieser, a high official in the war ministry, he first trained in sociology and law. In 1872, the year he took his degree, he encountered Austrian-school founder Carl Menger 's Grundsätze and switched his interest to economic ...

Source: The Austrian School - HET Website
Soon afterwards, the next great contributions of the Austrian School were made: Friedrich von Wieser (1889) detailed and expanded Menger's theory of imputation in production and alternative cost, while Eugen von Böhm-Bawerk (1889) developed his own distinctive time-dependent theory of capital and interest.

**Contexto gold:**

During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US Federal Reserve.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c14356` | 0.7809845209121704 | 6.5009965896606445 |
| 2 | `c14393` | 0.7993897199630737 | 3.595168113708496 |
| 3 | `c14357` | 0.8348337411880493 | 2.9086811542510986 |
| 4 | `c14358` | 0.5461061000823975 | 0.10713715851306915 |
| 5 | `c14372` | 0.5199143886566162 | -4.356766223907471 |

### [v1] #270 — wrong_local_context

**Pregunta:** Which egg-laying mammal has a duck-like bill?

**Respuesta esperada:** platypus

**Gold:** `c08595`

**Decisión:** local / local (score: 0.6424369812011719)

**Evidencia aceptada:**

It is widely agreed that the mallard (Anas platyrhynchos) is the ancestor of all breeds of domestic duck (with the exception of the Muscovy duck (Cairina moschata), which is not closely related to other ducks). Ducks are farmed mainly for their meat, eggs, and down. As is the case with chickens, various breeds have been developed, selected for egg-laying ability, fast growth, and a well-covered carcase. The most common commercial breed in the United Kingdom and the United States is the Pekin duck, which can lay 200 eggs a year and can reach a weight of 3.5 kg (7.7 lb) in 44 days. In the Western world, ducks are not as popular as chickens, because the latter produce larger quantities of white, lean meat and are easier to keep intensively, making the price of chicken meat lower than that of duck meat. While popular in haute cuisine, duck appears less frequently in the mass-market food industry. However, things are different in the East. Ducks are more popular there than chickens and are mostly still herded in the traditional way and selected for their ability to find sufficient food in harvested rice fields and other wet environments.

**Contexto gold:**

Most mammals are viviparous, giving birth to live young. However, the five species of monotreme, the platypuses and the echidnas, lay eggs. The monotremes have a sex determination system different from that of most other mammals. In particular, the sex chromosomes of a platypus are more like those of a chicken than those of a therian mammal. Like marsupials and most other mammals, monotreme young are larval and fetus-like, as the presence of epipubic bones prevents the expansion of the torso, forcing them to produce small young.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c08081` | 0.6424369812011719 | None |
| 2 | `c08079` | 0.4943903982639313 | None |
| 3 | `c08080` | 0.49136513471603394 | None |
| 4 | `c08578` | 0.4787144958972931 | None |
| 5 | `c08576` | 0.44712668657302856 | None |

### [v2] #270 — wrong_local_context

**Pregunta:** Which egg-laying mammal has a duck-like bill?

**Respuesta esperada:** platypus

**Gold:** `c08595`

**Decisión:** local / local (score: 0.6424369812011719)

**Evidencia aceptada:**

It is widely agreed that the mallard (Anas platyrhynchos) is the ancestor of all breeds of domestic duck (with the exception of the Muscovy duck (Cairina moschata), which is not closely related to other ducks). Ducks are farmed mainly for their meat, eggs, and down. As is the case with chickens, various breeds have been developed, selected for egg-laying ability, fast growth, and a well-covered carcase. The most common commercial breed in the United Kingdom and the United States is the Pekin duck, which can lay 200 eggs a year and can reach a weight of 3.5 kg (7.7 lb) in 44 days. In the Western world, ducks are not as popular as chickens, because the latter produce larger quantities of white, lean meat and are easier to keep intensively, making the price of chicken meat lower than that of duck meat. While popular in haute cuisine, duck appears less frequently in the mass-market food industry. However, things are different in the East. Ducks are more popular there than chickens and are mostly still herded in the traditional way and selected for their ability to find sufficient food in harvested rice fields and other wet environments.

**Contexto gold:**

Most mammals are viviparous, giving birth to live young. However, the five species of monotreme, the platypuses and the echidnas, lay eggs. The monotremes have a sex determination system different from that of most other mammals. In particular, the sex chromosomes of a platypus are more like those of a chicken than those of a therian mammal. Like marsupials and most other mammals, monotreme young are larval and fetus-like, as the presence of epipubic bones prevents the expansion of the torso, forcing them to produce small young.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c08081` | 0.6424369812011719 | -3.6455233097076416 |
| 2 | `c08578` | 0.4787144958972931 | -3.664125680923462 |
| 3 | `c08079` | 0.4943903982639313 | -6.878195285797119 |
| 4 | `c08576` | 0.44712668657302856 | -8.283820152282715 |
| 5 | `c08080` | 0.49136513471603394 | -9.778526306152344 |

### [v1] #121 — local_to_web

**Pregunta:** What settlement contains the pub called The Vine?

**Respuesta esperada:** Brierley Hill

**Gold:** `c02397`

**Decisión:** web / web (score: 0.6492300033569336)

**Evidencia aceptada:**

Source: Vine Inn, Pamphill - Wikipedia
The Vine Inn is a public house on Vine Hill in Pamphill, a village in Dorset, England. Originally a bakery, it was converted into a pub around 1900 and has been operated by the same family since 1910. Owned by the National Trust since 1989, it is noted for its remarkably unaltered early 20th-century interior and is included on the Campaign for Real Ale (CAMRA)'s National Inventory of Historic ...

Source: The Vine in Hannington was originally called the Wellington ...
The Vine in Hannington was originally called the Wellington Arms, a nod to the Duke of Wellington, whose estate once owned the land. It's the village's only pub and a popular stop for walkers following the Wayfarer's Walk.

**Contexto gold:**

It was the pub that first introduced the concept of the bar counter being used to serve the beer. Until that time beer establishments used to bring the beer out to the table or benches, as remains the practice in (for example) beer gardens and other drinking establishments in Germany. A bar might be provided for the manager to do paperwork while keeping an eye on his or her customers, but the casks of ale were kept in a separate taproom. When the first pubs were built, the main room was the public room with a large serving bar copied from the gin houses, the idea being to serve the maximum number of people in the shortest possible time. It became known as the public bar[citation needed]. The other, more private, rooms had no serving bar—they had the beer brought to them from the public bar. There are a number of pubs in the Midlands or the North which still retain this set up but these days the beer is fetched by the customer from the taproom or public bar. One of these is The Vine, known locally as The Bull and Bladder, in Brierley Hill near Birmingham, another the Cock at Broom, Bedfordshire a series of small rooms served drinks and food by waiting staff. In the Manchester district the public bar was known as the "vault", other rooms being the lounge and snug as usual elsewhere. By the early 1970s there was a tendency to change to one large drinking room and breweries were eager to invest in interior design and theming.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c02397` | 0.542912483215332 | None |
| 2 | `c02361` | 0.49478447437286377 | None |
| 3 | `c02360` | 0.49177441000938416 | None |
| 4 | `c19218` | 0.4836735725402832 | None |
| 5 | `c02409` | 0.47758692502975464 | None |

### [v2] #121 — local_to_web

**Pregunta:** What settlement contains the pub called The Vine?

**Respuesta esperada:** Brierley Hill

**Gold:** `c02397`

**Decisión:** web / web (score: 0.6492300033569336)

**Evidencia aceptada:**

Source: Vine Inn, Pamphill - Wikipedia
The Vine Inn is a public house on Vine Hill in Pamphill, a village in Dorset, England. Originally a bakery, it was converted into a pub around 1900 and has been operated by the same family since 1910. Owned by the National Trust since 1989, it is noted for its remarkably unaltered early 20th-century interior and is included on the Campaign for Real Ale (CAMRA)'s National Inventory of Historic ...

Source: The Vine in Hannington was originally called the Wellington ...
The Vine in Hannington was originally called the Wellington Arms, a nod to the Duke of Wellington, whose estate once owned the land. It's the village's only pub and a popular stop for walkers following the Wayfarer's Walk.

**Contexto gold:**

It was the pub that first introduced the concept of the bar counter being used to serve the beer. Until that time beer establishments used to bring the beer out to the table or benches, as remains the practice in (for example) beer gardens and other drinking establishments in Germany. A bar might be provided for the manager to do paperwork while keeping an eye on his or her customers, but the casks of ale were kept in a separate taproom. When the first pubs were built, the main room was the public room with a large serving bar copied from the gin houses, the idea being to serve the maximum number of people in the shortest possible time. It became known as the public bar[citation needed]. The other, more private, rooms had no serving bar—they had the beer brought to them from the public bar. There are a number of pubs in the Midlands or the North which still retain this set up but these days the beer is fetched by the customer from the taproom or public bar. One of these is The Vine, known locally as The Bull and Bladder, in Brierley Hill near Birmingham, another the Cock at Broom, Bedfordshire a series of small rooms served drinks and food by waiting staff. In the Manchester district the public bar was known as the "vault", other rooms being the lounge and snug as usual elsewhere. By the early 1970s there was a tendency to change to one large drinking room and breweries were eager to invest in interior design and theming.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c02360` | 0.49177441000938416 | -3.805739164352417 |
| 2 | `c02397` | 0.542912483215332 | -5.695976257324219 |
| 3 | `c02361` | 0.49478447437286377 | -5.787039756774902 |
| 4 | `c02409` | 0.47758692502975464 | -7.339799880981445 |
| 5 | `c19218` | 0.4836735725402832 | -9.479313850402832 |

### [v1] #169 — web_false_accept

**Pregunta:** What time does the clock on my wall show?

**Respuesta esperada:** (sin respuesta anotada)

**Gold:** `none`

**Decisión:** web / web (score: 0.5877883434295654)

**Evidencia aceptada:**

Source: Wall Clock Repair Guide: Step-by-Step Instructions - Clockworks
Sep 3, 2025 · A wall clock isn’t just a timekeeper—it’s often a piece of home décor and, in many cases, a family heirloom. But when it stops working or begins losing time, it can quickly become frustrating. Fortunately, most wall clock problems can be solved with careful troubleshooting and a few straightforward repairs. This step-by-step guide will walk you through how to repair a wall clock, from ...

Source: Echo Wall Clock Time is Incorrect - Amazon Customer Service
What to do if the Echo Wall Clock is displaying the wrong time. Check the time on the paired Echo device. Check the pairing of your device. Make sure that the hands of the clock are correctly attached.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c03190` | 0.4599437713623047 | None |
| 2 | `c12683` | 0.43878185749053955 | None |
| 3 | `c14087` | 0.43548783659935 | None |
| 4 | `c12696` | 0.41608890891075134 | None |
| 5 | `c07053` | 0.40598851442337036 | None |

### [v1] #105 — wrong_local_context

**Pregunta:** When was Dyrrachium captured by the Normans?

**Respuesta esperada:** 1082

**Gold:** `c19041`

**Decisión:** local / local (score: 0.8380846977233887)

**Evidencia aceptada:**

The further decline of Byzantine state-of-affairs paved the road to a third attack in 1185, when a large Norman army invaded Dyrrachium, owing to the betrayal of high Byzantine officials. Some time later, Dyrrachium—one of the most important naval bases of the Adriatic—fell again to Byzantine hands.

**Contexto gold:**

Robert Guiscard, an other Norman adventurer previously elevated to the dignity of count of Apulia as the result of his military successes, ultimately drove the Byzantines out of southern Italy. Having obtained the consent of pope Gregory VII and acting as his vassal, Robert continued his campaign conquering the Balkan peninsula as a foothold for western feudal lords and the Catholic Church. After allying himself with Croatia and the Catholic cities of Dalmatia, in 1081 he led an army of 30,000 men in 300 ships landing on the southern shores of Albania, capturing Valona, Kanina, Jericho (Orikumi), and reaching Butrint after numerous pillages. They joined the fleet that had previously conquered Corfu and attacked Dyrrachium from land and sea, devastating everything along the way. Under these harsh circumstances, the locals accepted the call of emperor Alexius I Comnenus to join forces with the Byzantines against the Normans. The Albanian forces could not take part in the ensuing battle because it had started before their arrival. Immediately before the battle, the Venetian fleet had secured a victory in the coast surrounding the city. Forced to retreat, Alexius ceded the command to a high Albanian official named Comiscortes in the service of Byzantium. The city's garrison resisted until February 1082, when Dyrrachium was betrayed to the Normans by the Venetian and Amalfitan merchants who had settled there. The Normans were now free to penetrate into the hinterland; they took Ioannina and some minor cities in southwestern Macedonia and Thessaly before appearing at the gates of Thessalonica. Dissension among the high ranks coerced the Normans to retreat to Italy. They lost Dyrrachium, Valona, and Butrint in 1085, after the death of Robert.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c19043` | 0.8380846977233887 | None |
| 2 | `c19042` | 0.7853317260742188 | None |
| 3 | `c19041` | 0.7319248914718628 | None |
| 4 | `c19053` | 0.5594677925109863 | None |
| 5 | `c19039` | 0.5328436493873596 | None |

### [v2] #105 — wrong_local_context

**Pregunta:** When was Dyrrachium captured by the Normans?

**Respuesta esperada:** 1082

**Gold:** `c19041`

**Decisión:** local / local (score: 0.8380846977233887)

**Evidencia aceptada:**

The further decline of Byzantine state-of-affairs paved the road to a third attack in 1185, when a large Norman army invaded Dyrrachium, owing to the betrayal of high Byzantine officials. Some time later, Dyrrachium—one of the most important naval bases of the Adriatic—fell again to Byzantine hands.

**Contexto gold:**

Robert Guiscard, an other Norman adventurer previously elevated to the dignity of count of Apulia as the result of his military successes, ultimately drove the Byzantines out of southern Italy. Having obtained the consent of pope Gregory VII and acting as his vassal, Robert continued his campaign conquering the Balkan peninsula as a foothold for western feudal lords and the Catholic Church. After allying himself with Croatia and the Catholic cities of Dalmatia, in 1081 he led an army of 30,000 men in 300 ships landing on the southern shores of Albania, capturing Valona, Kanina, Jericho (Orikumi), and reaching Butrint after numerous pillages. They joined the fleet that had previously conquered Corfu and attacked Dyrrachium from land and sea, devastating everything along the way. Under these harsh circumstances, the locals accepted the call of emperor Alexius I Comnenus to join forces with the Byzantines against the Normans. The Albanian forces could not take part in the ensuing battle because it had started before their arrival. Immediately before the battle, the Venetian fleet had secured a victory in the coast surrounding the city. Forced to retreat, Alexius ceded the command to a high Albanian official named Comiscortes in the service of Byzantium. The city's garrison resisted until February 1082, when Dyrrachium was betrayed to the Normans by the Venetian and Amalfitan merchants who had settled there. The Normans were now free to penetrate into the hinterland; they took Ioannina and some minor cities in southwestern Macedonia and Thessaly before appearing at the gates of Thessalonica. Dissension among the high ranks coerced the Normans to retreat to Italy. They lost Dyrrachium, Valona, and Butrint in 1085, after the death of Robert.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c19043` | 0.8380846977233887 | 6.888434410095215 |
| 2 | `c19042` | 0.7853317260742188 | 5.849514007568359 |
| 3 | `c19041` | 0.7319248914718628 | 4.198428153991699 |
| 4 | `c19053` | 0.5594677925109863 | -1.8366129398345947 |
| 5 | `c19039` | 0.5328436493873596 | -3.1215901374816895 |

### [v1] #174 — local_to_web

**Pregunta:** Which work by von Neumann came out in 1944?

**Respuesta esperada:** Theory of Games and Economic Behavior

**Gold:** `c12800`

**Decisión:** web / web (score: 0.6639288067817688)

**Evidencia aceptada:**

Source: John von Neumann - Wikipedia
John von Neumann (/ vɒn ˈnɔɪmən / von NOY-mən; Hungarian: Neumann János Lajos; [note 2] December 28, 1903 – February 8, 1957) was a Hungarian and American mathematician, physicist, computer scientist and engineer.

Source: Theory of Games and Economic Behavior - John von Neumann
This is the classic work upon which modern-day game theory is based. What began more than sixty years ago as a modest proposal that a mathematician and an economist write a short paper together blossomed, in 1944, when Princeton University Press published Theory of Games and Economic Behavior. In it, John von Neumann and Oskar Morgenstern conceived a groundbreaking mathematical theory of ...

**Contexto gold:**

Such strategies, which minimize the maximum loss for each player, are called optimal. Von Neumann showed that their minimaxes are equal (in absolute value) and contrary (in sign). Von Neumann improved and extended the minimax theorem to include games involving imperfect information and games with more than two players, publishing this result in his 1944 Theory of Games and Economic Behavior (written with Oskar Morgenstern). Morgenstern wrote a paper on game theory and thought he would show it to von Neumann because of his interest in the subject. He read it and said to Morgenstern that he should put more in it. This was repeated a couple of times, and then von Neumann became a coauthor and the paper became 100 pages long. Then it became a book. The public interest in this work was such that The New York Times ran a front-page story. In this book, von Neumann declared that economic theory needed to use functional analytic methods, especially convex sets and topological fixed-point theorem, rather than the traditional differential calculus, because the maximum-operator did not preserve differentiable functions.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c12769` | 0.6199952363967896 | None |
| 2 | `c12818` | 0.6193385124206543 | None |
| 3 | `c12817` | 0.5960043668746948 | None |
| 4 | `c12767` | 0.5896427631378174 | None |
| 5 | `c12814` | 0.5848144888877869 | None |

### [v2] #174 — unnecessary_abstention

**Pregunta:** Which work by von Neumann came out in 1944?

**Respuesta esperada:** Theory of Games and Economic Behavior

**Gold:** `c12800`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Such strategies, which minimize the maximum loss for each player, are called optimal. Von Neumann showed that their minimaxes are equal (in absolute value) and contrary (in sign). Von Neumann improved and extended the minimax theorem to include games involving imperfect information and games with more than two players, publishing this result in his 1944 Theory of Games and Economic Behavior (written with Oskar Morgenstern). Morgenstern wrote a paper on game theory and thought he would show it to von Neumann because of his interest in the subject. He read it and said to Morgenstern that he should put more in it. This was repeated a couple of times, and then von Neumann became a coauthor and the paper became 100 pages long. Then it became a book. The public interest in this work was such that The New York Times ran a front-page story. In this book, von Neumann declared that economic theory needed to use functional analytic methods, especially convex sets and topological fixed-point theorem, rather than the traditional differential calculus, because the maximum-operator did not preserve differentiable functions.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c12818` | 0.6193385124206543 | 3.148897171020508 |
| 2 | `c12769` | 0.6199952363967896 | 1.05678391456604 |
| 3 | `c12767` | 0.5896427631378174 | 0.4174630641937256 |
| 4 | `c12814` | 0.5848144888877869 | -0.597332239151001 |
| 5 | `c12817` | 0.5960043668746948 | -0.6552202701568604 |

### [v1] #69 — unnecessary_abstention

**Pregunta:** On what date did the Grand Canyon mid-air collision occur?

**Respuesta esperada:** 1956

**Gold:** `c05938`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

The approaching era of jet travel, and a series of midair collisions (most notable was the 1956 Grand Canyon mid-air collision), prompted passage of the Federal Aviation Act of 1958. This legislation gave the CAA's functions to a new independent body, the Federal Aviation Agency. The act transferred air safety regulation from the CAB to the new FAA, and also gave the FAA sole responsibility for a common civil-military system of air navigation and air traffic control. The FAA's first administrator, Elwood R. Quesada, was a former Air Force general and adviser to President Eisenhower.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c05938` | 0.49353736639022827 | None |
| 2 | `c06697` | 0.4155690670013428 | None |
| 3 | `c00365` | 0.40961989760398865 | None |
| 4 | `c19539` | 0.37844714522361755 | None |
| 5 | `c00356` | 0.37822791934013367 | None |

### [v2] #69 — unnecessary_abstention

**Pregunta:** On what date did the Grand Canyon mid-air collision occur?

**Respuesta esperada:** 1956

**Gold:** `c05938`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

The approaching era of jet travel, and a series of midair collisions (most notable was the 1956 Grand Canyon mid-air collision), prompted passage of the Federal Aviation Act of 1958. This legislation gave the CAA's functions to a new independent body, the Federal Aviation Agency. The act transferred air safety regulation from the CAB to the new FAA, and also gave the FAA sole responsibility for a common civil-military system of air navigation and air traffic control. The FAA's first administrator, Elwood R. Quesada, was a former Air Force general and adviser to President Eisenhower.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c05938` | 0.49353736639022827 | 5.453604698181152 |
| 2 | `c06697` | 0.4155690670013428 | -6.747252941131592 |
| 3 | `c19539` | 0.37844714522361755 | -8.654759407043457 |
| 4 | `c00356` | 0.37822791934013367 | -9.2355318069458 |
| 5 | `c00365` | 0.40961989760398865 | -9.579676628112793 |

### [v1] #57 — local_to_web

**Pregunta:** What PC magazine said that the iPod had "altered the landscape for portable audio players"?

**Respuesta esperada:** PC World

**Gold:** `c00267`

**Decisión:** web / web (score: 0.8004778623580933)

**Evidencia aceptada:**

Source: iPod - Wikipedia
PC World wrote that iPod line has "altered the landscape for portable audio players". [125] The iPod has also been credited with accelerating shifts within the music industry.

Source: IPod - Apple Wiki | FandomiPod Shuffle - WikipediaThe 25 Weirdest Gadgets of All TimeIPod - WikiwandSteve Jobs in his own words - CBS NewsThe Apple + HP iPod Partnership Everyone Forgot About - Yahoo
The iPod was a line of portable media players and multi-purpose pocket computers designed and marketed by Apple Inc. The first version was released on November 10, 2001, 10 months after the Macintosh version of iTunes was released. Like other digital music players, some versions of the iPod can serve as external data storage devices. Prior to macOS 10.15, Apple's iTunes software (and other alternative software) could be used to transfer music, photos, videos, games, contact information, e-mail settings, Web bookmarks, and calendars to the devices supporting these features from computers using certain versions of Apple macOS and Microsoft Windows operating systems. See full list on apple.fandom.com Apple made the Newton from 1993 to 1998 and made the eMate from 1997 to 1998. Following the lackluster sales of these devices, Apple wanted a mobile device and so started to develop a personal media player, which would become the iPod. The iPod was released in late 2001. The iPod line came from Apple's "digital hub" category, when the company began creating software for the growing market of personal digital devices. Digital cameras, camcorders, and organizers had well-established mainstream markets, but the company found existing digital music players "big and clunky or small and useless" with user interfaces that were "unbelievably awful," so Apple decided to develop its own. As ordered by CEO Steve Jobs, Apple's hardware engineering chief Jon Rubinstein assembled a team of engineers to design the iPod line, including hardware engineers Tony Fadell and Michael Dhuey, and design engineer Jonathan Ive. Rubinstein had already discovered the Toshiba hard disk drive while meeting with an Apple supplier in Japan, and purchased the rights to it for Apple, and had also already worked out how the screen, battery, and other key elements would work. The aesthetic was inspired by the 1958 Braun T3 transistor radio designed by Dieter Rams, while the wheel-based user interface was prompted by Bang & Olufsen's BeoCom 6000 telephone. The product ("the Walkman of the twenty-first century") was developed in less than one year and unveiled on October 23, 2001. Jobs announced it as a Mac-compatible product with a 5 GB hard drive that put "1,000 songs in your pocket." Apple did not develop the iPod software — sometimes called iPod OS — entirely in-house; instead it purchased a reference platform from PortalPlayer, based on two ARM cores and used by the iPod to manage disk drivers, power management, and the real-time microkernel. The iPod OS was developed on PCs using ARM development kits, and was written in C++. The platform had rudimentary software running on a commercial microkernel embedded operating system, licensed from Quadros. PortalPlayer had previously been working on an IBM-branded MP3 player with Bluetooth headphones. Apple contracted another company, Pixo, to help design and implement the user interface (as well as Unicode, memory management, and event processing) under the direct supervision of Steve Jobs. As development progressed, Apple continued to refine the software's look and feel, rewriting much of the code. Starting with the iPod Mini, the Chicago font was replaced with Espy Sans. Later iPods switched fonts again to Podium Sans—a font similar to Apple's corporate font, Myriad. Color display iPods then adopted some Mac OS X themes like Aqua progress bars, and brushed metal meant to evoke a combination lock. In 2007, Apple modified the iPod interface again with the introduction of the sixth-generation iPod classic and third-generation iPod nano by changing the font to Helvetica and, in most cases, splitting the screen in half by displaying the menus on the left and album artwork, photos, or videos on the right (whichever was appropriate for the selected item). In 2006 Apple presented a special edition for iPod 5G of Irish rock band U2. Like its predecessor, this iPod has the signatures of the four members of the band engraved on its back, but this one was the first time the company changed the color of the metal (not silver but black). This iPod was only available with 30 GB of storage capacity. The special edition entitled purchasers to an exclusive video with 33 minutes of interviews and performance by U2, downloadable from the iTunes Store. Before Apple had chosen a name for the music player, it was known by the code name P68. The name iPod was proposed by Vinnie Chieco, a freelance copywriter, who (with others) was called by Apple to figure out how to introduce the new player to the public. After Chieco saw a prototype, he thought of the movie 2001: A Space Odyssey and the phrase "Open the pod bay doors, Hal", which refers to the white EVA Pods of the Discovery One spaceship. Chieco saw an analogy to the relationship between the spaceship and the smaller independent pods in the relationship between a personal computer and the music player. Apple researched the trademark and found that it was already in use. Joseph N. Grasso of New Jersey had originally listed an "iPod" trademark with the U.S. Patent and Trademark Office (USPTO) in July 2000 for Internet kiosks. The first iPod kiosks had been demonstrated to the public in New Jersey in March 1998, and commercial use began in January 2000 but had apparently been discontinued by 2001. The trademark was registered by the USPTO in November 2003, and Grasso assigned it to Apple Computer, Inc. in 2005. The earliest recorded use in commerce of an "iPod" trademark was in 1991 by Chrysalis Corp. of Sturgis, Michigan, styled "iPOD", for office furniture. See full list on apple.fandom.com Audio The third-generation iPod had a weak bass response, as shown in audio tests. The combination of the undersized DC-blocking capacitors and the typical low impedance of most consumer headphones form a high-pass filter, which attenuates the low-frequency bass output. Similar capacitors were used in the fourth-generation iPods. The problem is reduced when using high-impedance headphones and is completely masked when driving high-impedance (line level) loads, such as an external headphone amplifier. The first-generation iPod Shuffle uses a dual-transistor output stage, rather than a single capacitor-coupled output, and does not exhibit reduced bass response for any load. For all iPods released in 2006 and earlier, some equalizer (EQ) sound settings would distort the bass sound far too easily, even on undemanding songs. This would happen for EQ settings like R&B, Rock, Acoustic, and Bass Booster, because the equalizer amplified the digital audio level beyond the software's limit, causing distortion (clipping) on bass instruments. From the fifth-generation iPod on, Apple introduced a user-configurable volume limit in response to concerns about hearing loss. Users report that in the sixth-generation iPod, the maximum volume output level is limited to 100 dB in EU markets. Apple previously had to remove iPods from shelves in France for exceeding this legal limit. However, users who have bought a new sixth-generation iPod in late 2013 have reported a new option that allowed them to disable the EU volume limit. It has been said that these new iPods came with an updated software that allowed this change. Older sixth-generation iPods, however, are unable to update to this software version. Connectivity Originally, a FireWire connection to the host computer was used to update songs or recharge the battery. The battery could also be charged with a power adapter that was included with the first four generations. The third generation began including a 30-pin dock connector, allowing for FireWire or USB connectivity. This provided better compatibility with non-Apple machines, as most of them did not have FireWire ports at the time. Eventually, Apple began shipping iPods with USB cables instead of FireWire, although the latter was available separately. As of the first-generation iPod Nano and the fifth-generation iPod Classic, Apple discontinued using FireWire for data transfer (while still allowing for use of FireWire to charge the device) in an attempt to reduce cost and form factor. As of the second-generation iPod touch and the fourth-generation iPod Nano, FireWire charging ability has been removed. The second-, third-, and fourth-generation iPod Shuffle uses a single 3.5 mm minijack phone connector which acts as both a headphone jack or a USB data and charging port for the dock/cable. The dock connector also allowed the iPod to connect to accessories, which often supplement the iPod's music, video, and photo playback. Apple sells a few accessories, such as the now-discontinued iPod Hi-Fi, but most are manufactured by third parties such as Belkin and Griffin. Some peripherals use their own interface, while others use the iPod's own screen. Because the dock connector is a proprietary interface, the implementation of the interface requires paying royalties to Apple. Apple introduced a new 8-pin dock connector, named Lightning, on September 12, 2012 with their announcement of the iPhone 5, the 5th-generation iPod touch, and the 7th-generation iPod nano, which all feature it. The new connector replaces the older 30-pin dock connector used by older iPods, iPhones, and iPads. Apple Lightning cables have pins on both sides of the plug so it can be inserted with either side facing up. Bluetooth connectivity was added to the last model of the iPod nano, and Wi-Fi to all models of the iPod touch. Accessories Many accessories have been made for the iPod line. A large number are made by third party companies, although many, such as the iPod Hi-Fi, are made by Apple. Some accessories add extra features that other music players have, such as sound recorders, FM radio tuners, wired remote controls, and audio/visual cables for TV connections. Other accessories offer unique features like the Nike+iPod pedometer and the iPod Camera Connector. Other notable accessories include external speakers, wireless remote controls, protective case, screen films, and wireless earphones. Among the first accessory manufacturers were Griffin Technology, Belkin, JBL, Bose, Monster Cable, and SendStation. BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan, Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda}, Renault, Infiniti, Scion, and Volkswagen. offers standard iPod connectivity on all their cars. Gecko Gear, founded in 2006, sells 100 accessories ranging from protective covers to cases, screen protectors to armbands. Some independent stereo manufacturers including JVC, Pioneer, Kenwood, Alpine, Sony, and Harman Kardon also have iPod-specific integration solutions. Alternative connection methods include adapter kits (that use the cassette deck or the CD changer port), audio input jacks, and FM transmitters such as the iTrip—although personal FM transmitters are illegal in some countries. Many car manufacturers have added audio input jacks as standard. Beginning in mid-2007, four major airlines, United, Continental, Delta, and Emirates, reached agreements to install iPod seat connections. The free service will allow passengers to power and charge an iPod, and view video and music libraries on individual seat-back displays. Originally KLM and Air France were reported to be part of the deal with Apple, but they later released statements explaining that they were only contemplating the possibility of incorporating such systems. See full list on apple.fandom.com The iPod line can play several audio file formats including MP3, AAC/M4A, Protected AAC, AIFF, WAV, Audible audiobook, and Apple Lossless. The iPod Photo introduced the ability to display JPEG, BMP, GIF, TIFF, and PNG image file formats. Fifth- and sixth-generation iPod Classic models, as well as third-generation iPod Nano models, can also play MPEG-4 (H.264/AVC) and QuickTime video formats, with restrictions on video dimensions, encoding techniques and data rates. Originally, iPod software only worked with Classic Mac OS and macOS; iPod software for Microsoft Windows was launched with the second-generation model. Unlike most other media players, Apple does not support Microsoft's WMA audio format—but a converter for WMA files without digital rights management (DRM) is provided with the Windows version of iTunes. MIDI files also cannot be played, but can be converted to audio files using the "Advanced" menu in iTunes. Alternative open-source audio formats, such as Ogg Vorbis and FLAC, are not supported without installing custom firmware onto an iPod (e.g., Rockbox). During installation, an iPod is associated with one host computer. Each time an iPod connects to its host computer, iTunes can synchronize entire music libraries or music playlists either automatically or manually. Song ratings can be set on an iPod and synchronized later to the iTunes library, and vice versa. A user can access, play, and add music on a second computer if an iPod is set to manual and not automatic sync, but anything added or edited will be reversed upon connecting and syncing with the main computer and its library. If a user wishes to automatically sync music with another computer, an iPod's library will be entirely wiped and replaced with the other computer's library. See full list on apple.fandom.com The iPod Shuffle (stylized and marketed as iPod shuffle) is a discontinued digital audio player designed and formerly marketed by Apple. It was the smallest model in Apple's iPod family, and was the first to use flash memory. Jul 7, 2016 · Here is TIME's list of the 25 outright weirdest gadgets of all time, from flying cars to wrist-mounted computers. The iPod is a discontinued series of portable media players and multi-purpose mobile devices that was designed and marketed by Apple from 2001 to 2022. The first version was released on November 10, 2001, 10 months after the Macintosh version of iTunes was released. Apple has sold an estimated 450 million iPods. Apple officially discontinued the iPod product line on May 10, 2022. The iPod is ... Oct 6, 2011 · For many people, Apple co-founder Steve Jobs spoke most vividly through the distinctive consumer electronics products and services he ushered into the world--the Mac, the NeXT computer, the iPhone ... Nov 11, 2025 · When Apple released the original iPod in 2001, it was a game changer. Portable music players capable of playing MP3 files had been on the market for a few years, but all were constrained by the ...

**Contexto gold:**

iPods have won several awards ranging from engineering excellence,[not in citation given] to most innovative audio product, to fourth best computer product of 2006. iPods often receive favorable reviews; scoring on looks, clean design, and ease of use. PC World says that iPod line has "altered the landscape for portable audio players". Several industries are modifying their products to work better with both the iPod line and the AAC audio format. Examples include CD copy-protection schemes, and mobile phones, such as phones from Sony Ericsson and Nokia, which play AAC files rather than WMA.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c00267` | 0.6460270285606384 | None |
| 2 | `c00227` | 0.6322200894355774 | None |
| 3 | `c00226` | 0.6114438772201538 | None |
| 4 | `c00221` | 0.5940870642662048 | None |
| 5 | `c00270` | 0.5663406848907471 | None |

### [v1] #60 — unnecessary_abstention

**Pregunta:** Which studio developed Baldur's Gate 3?

**Respuesta esperada:** Larian Studios

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c05116` | 0.4252249002456665 | None |
| 2 | `c15660` | 0.4018436074256897 | None |
| 3 | `c12831` | 0.3915216624736786 | None |
| 4 | `c02781` | 0.3830946087837219 | None |
| 5 | `c19756` | 0.3686539828777313 | None |

### [v2] #60 — unnecessary_abstention

**Pregunta:** Which studio developed Baldur's Gate 3?

**Respuesta esperada:** Larian Studios

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c12831` | 0.3915216624736786 | -5.419744968414307 |
| 2 | `c05116` | 0.4252249002456665 | -7.158866882324219 |
| 3 | `c19756` | 0.3686539828777313 | -9.962475776672363 |
| 4 | `c02781` | 0.3830946087837219 | -10.672037124633789 |
| 5 | `c15660` | 0.4018436074256897 | -11.066228866577148 |

### [v1] #328 — unnecessary_abstention

**Pregunta:** When was the RhB system first tested in a trial?

**Respuesta esperada:** 1913

**Gold:** `c15264`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

High-voltage AC overhead systems are not only for standard gauge national networks. The meter gauge Rhaetian Railway (RhB) and the neighbouring Matterhorn Gotthard Bahn (MGB) operate on 11 kV at 16.7 Hz frequency. Practice has proven that both Swiss and German 15 kV trains can operate under these lower voltages. The RhB started trials of the 11 kV system in 1913 on the Engadin line (St. Moritz-Scuol/Tarasp). The MGB constituents Furka-Oberalp-Bahn (FO) and Brig-Visp-Zermatt Bahn (BVZ) introduced their electric services in 1941 and 1929 respectively, adopting the already proven RhB system.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c16073` | 0.4527820646762848 | None |
| 2 | `c07345` | 0.4278005361557007 | None |
| 3 | `c16071` | 0.42242303490638733 | None |
| 4 | `c15264` | 0.41707438230514526 | None |
| 5 | `c13824` | 0.39475566148757935 | None |

### [v2] #328 — unnecessary_abstention

**Pregunta:** When was the RhB system first tested in a trial?

**Respuesta esperada:** 1913

**Gold:** `c15264`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

High-voltage AC overhead systems are not only for standard gauge national networks. The meter gauge Rhaetian Railway (RhB) and the neighbouring Matterhorn Gotthard Bahn (MGB) operate on 11 kV at 16.7 Hz frequency. Practice has proven that both Swiss and German 15 kV trains can operate under these lower voltages. The RhB started trials of the 11 kV system in 1913 on the Engadin line (St. Moritz-Scuol/Tarasp). The MGB constituents Furka-Oberalp-Bahn (FO) and Brig-Visp-Zermatt Bahn (BVZ) introduced their electric services in 1941 and 1929 respectively, adopting the already proven RhB system.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c15264` | 0.41707438230514526 | 4.519572734832764 |
| 2 | `c16071` | 0.42242303490638733 | -2.0991907119750977 |
| 3 | `c16073` | 0.4527820646762848 | -2.6340396404266357 |
| 4 | `c07345` | 0.4278005361557007 | -3.7607903480529785 |
| 5 | `c13824` | 0.39475566148757935 | -11.079479217529297 |

### [v1] #187 — local_to_web

**Pregunta:** Who advocated creating an agency devoted exclusively to undermining the ideology of Islamism?

**Respuesta esperada:** Christian Whiton

**Gold:** `c20055`

**Decisión:** web / web (score: 0.5129814147949219)

**Evidencia aceptada:**

Source: The Challenge of Dawa: Political Islam as Ideology and ...
Mar 21, 2017 · The purpose of this report is to suggest the basis for a new anti-dawa strategy, designed to check the advance of political Islam as an ideology and a movement. In the first part, I describe the constitution of political Islam: the foundational principles, terminology, and objectives of Islamist ideology.

Source: Islamism - Wikipedia
Islamism is a range of religious and political ideological movements that believe that Islam should influence political systems. [1] Its proponents believe Islam is innately political, and that Islam as a political system is superior to communism, liberal democracy, capitalism, and other alternatives in achieving a just, successful society. [2]

**Contexto gold:**

The U.S. government has engaged in efforts to counter Islamism, or violent Islamism, since 2001. These efforts were centred in the U.S. around public diplomacy programmes conducted by the State Department. There have been calls to create an independent agency in the U.S. with a specific mission of undermining Islamism and jihadism. Christian Whiton, an official in the George W. Bush administration, called for a new agency focused on the nonviolent practice of "political warfare" aimed at undermining the ideology. U.S. Defense Secretary Robert Gates called for establishing something similar to the defunct U.S. Information Agency, which was charged with undermining the communist ideology during the Cold War.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c20055` | 0.604163408279419 | None |
| 2 | `c20040` | 0.5854336023330688 | None |
| 3 | `c20030` | 0.5646845102310181 | None |
| 4 | `c20020` | 0.5555808544158936 | None |
| 5 | `c09979` | 0.5175284147262573 | None |

### [v1] #119 — local_to_web

**Pregunta:** What does the Royal Institute of British Architects recognize with the Stirling Prize?

**Respuesta esperada:** the best new building of the year

**Gold:** `c03261`

**Decisión:** web / web (score: 0.8975216150283813)

**Evidencia aceptada:**

Source: Stirling Prize - Wikipedia
The Royal Institute of British Architects Stirling Prize is a British prize for excellence in architecture. It is named after the architect James Stirling, organised and awarded annually by the Royal Institute of British Architects (RIBA). [1]

Source: RIBA awards showcasing the best in architecture - RIBA Journal
Jul 16, 2026 · Architecture awards showcasing the best designs across the UK and beyond from the Royal Institute of British Architects

**Contexto gold:**

RIBA runs many awards including the Stirling Prize for the best new building of the year, the Royal Gold Medal (first awarded in 1848), which honours a distinguished body of work, and the Stephen Lawrence Prize for projects with a construction budget of less than £500,000. The RIBA also awards the President's Medals for student work, which are regarded as the most prestigious awards in architectural education, and the RIBA President's Awards for Research. The RIBA European Award was inaugurated in 2005 for work in the European Union, outside the UK. The RIBA National Award and the RIBA International Award were established in 2007. Since 1966, the RIBA also judges regional awards which are presented locally in the UK regions (East, East Midlands, London, North East, North West, Northern Ireland, Scotland, South/South East, South West/Wessex, Wales, West Midlands and Yorkshire).

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c03240` | 0.5275595188140869 | None |
| 2 | `c03241` | 0.5176067352294922 | None |
| 3 | `c03261` | 0.5119492411613464 | None |
| 4 | `c11830` | 0.502267599105835 | None |
| 5 | `c19983` | 0.48264095187187195 | None |

### [v2] #119 — unnecessary_abstention

**Pregunta:** What does the Royal Institute of British Architects recognize with the Stirling Prize?

**Respuesta esperada:** the best new building of the year

**Gold:** `c03261`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

RIBA runs many awards including the Stirling Prize for the best new building of the year, the Royal Gold Medal (first awarded in 1848), which honours a distinguished body of work, and the Stephen Lawrence Prize for projects with a construction budget of less than £500,000. The RIBA also awards the President's Medals for student work, which are regarded as the most prestigious awards in architectural education, and the RIBA President's Awards for Research. The RIBA European Award was inaugurated in 2005 for work in the European Union, outside the UK. The RIBA National Award and the RIBA International Award were established in 2007. Since 1966, the RIBA also judges regional awards which are presented locally in the UK regions (East, East Midlands, London, North East, North West, Northern Ireland, Scotland, South/South East, South West/Wessex, Wales, West Midlands and Yorkshire).

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c03261` | 0.5119492411613464 | 4.1339545249938965 |
| 2 | `c03241` | 0.5176067352294922 | 1.529037356376648 |
| 3 | `c03240` | 0.5275595188140869 | 0.7617380619049072 |
| 4 | `c11830` | 0.502267599105835 | -8.24245548248291 |
| 5 | `c19983` | 0.48264095187187195 | -10.149299621582031 |

### [v1] #291 — unnecessary_abstention

**Pregunta:** At what location was a hoard dating from Visigothic Spain discovered?

**Respuesta esperada:** Guarrazar

**Gold:** `c04807`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Carolingian art was produced for a small group of figures around the court, and the monasteries and churches they supported. It was dominated by efforts to regain the dignity and classicism of imperial Roman and Byzantine art, but was also influenced by the Insular art of the British Isles. Insular art integrated the energy of Irish Celtic and Anglo-Saxon Germanic styles of ornament with Mediterranean forms such as the book, and established many characteristics of art for the rest of the medieval period. Surviving religious works from the Early Middle Ages are mostly illuminated manuscripts and carved ivories, originally made for metalwork that has since been melted down. Objects in precious metals were the most prestigious form of art, but almost all are lost except for a few crosses such as the Cross of Lothair, several reliquaries, and finds such as the Anglo-Saxon burial at Sutton Hoo and the hoards of Gourdon from Merovingian France, Guarrazar from Visigothic Spain and Nagyszentmiklós near Byzantine territory. There are survivals from the large brooches in fibula or penannular form that were a key piece of personal adornment for elites, including the Irish Tara Brooch. Highly decorated books were mostly Gospel Books and these have survived in larger numbers, including the Insular Book of Kells, the Book of Lindisfarne, and the imperial Codex Aureus of St. Emmeram, which is one of the few to retain its "treasure binding" of gold encrusted with jewels. Charlemagne's court seems to have been responsible for the acceptance of figurative monumental sculpture in Christian art, and by the end of the period near life-sized figures such as the Gero Cross were common in important churches.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c01890` | 0.5137326717376709 | None |
| 2 | `c04207` | 0.5067638754844666 | None |
| 3 | `c05379` | 0.5032057166099548 | None |
| 4 | `c11889` | 0.4931238293647766 | None |
| 5 | `c04023` | 0.4858681261539459 | None |

### [v2] #291 — local_to_web

**Pregunta:** At what location was a hoard dating from Visigothic Spain discovered?

**Respuesta esperada:** Guarrazar

**Gold:** `c04807`

**Decisión:** web / web (score: 0.6693229079246521)

**Evidencia aceptada:**

Source: In 2013, Pedro Bosque was walking a plowed field in Spain and ...
Jun 23, 2026 · Science News: In 2013, farmer Pedro Bosque discovered a Visigothic treasure hoard while walking in a plowed field in Spain. This find reveals the connection between agriculture and history ...

Source: Guarrazar Hoard — Google Arts & Culture
The hoard was discovered by chance in 1858 near Guarrazar fountain by locals in Guadamur, and included numerous gold and silver objects, gifts or pious donations from kings and other senior civil and religious figures to a large church or monastery in Toledo.

**Contexto gold:**

Carolingian art was produced for a small group of figures around the court, and the monasteries and churches they supported. It was dominated by efforts to regain the dignity and classicism of imperial Roman and Byzantine art, but was also influenced by the Insular art of the British Isles. Insular art integrated the energy of Irish Celtic and Anglo-Saxon Germanic styles of ornament with Mediterranean forms such as the book, and established many characteristics of art for the rest of the medieval period. Surviving religious works from the Early Middle Ages are mostly illuminated manuscripts and carved ivories, originally made for metalwork that has since been melted down. Objects in precious metals were the most prestigious form of art, but almost all are lost except for a few crosses such as the Cross of Lothair, several reliquaries, and finds such as the Anglo-Saxon burial at Sutton Hoo and the hoards of Gourdon from Merovingian France, Guarrazar from Visigothic Spain and Nagyszentmiklós near Byzantine territory. There are survivals from the large brooches in fibula or penannular form that were a key piece of personal adornment for elites, including the Irish Tara Brooch. Highly decorated books were mostly Gospel Books and these have survived in larger numbers, including the Insular Book of Kells, the Book of Lindisfarne, and the imperial Codex Aureus of St. Emmeram, which is one of the few to retain its "treasure binding" of gold encrusted with jewels. Charlemagne's court seems to have been responsible for the acceptance of figurative monumental sculpture in Christian art, and by the end of the period near life-sized figures such as the Gero Cross were common in important churches.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c01890` | 0.5137326717376709 | -3.823704719543457 |
| 2 | `c04023` | 0.4858681261539459 | -5.342013359069824 |
| 3 | `c11889` | 0.4931238293647766 | -8.805237770080566 |
| 4 | `c04207` | 0.5067638754844666 | -9.151100158691406 |
| 5 | `c05379` | 0.5032057166099548 | -10.494474411010742 |

### [v1] #158 — wrong_local_context

**Pregunta:** What share of the total population did the szlachta constitute in 1791?

**Respuesta esperada:** 8%

**Gold:** `c04119`

**Decisión:** local / local (score: 0.6521190404891968)

**Evidencia aceptada:**

The sovereignty of szlachta was ended in 1795 by Partitions of Poland, and until 1918 their legal status was dependent on policies of the Russian Empire, the Kingdom of Prussia or the Habsburg Monarchy.

**Contexto gold:**

Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However, according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic (mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.) By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be completely dissolved by March Constitution of Poland in 1921.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04116` | 0.6521190404891968 | None |
| 2 | `c04096` | 0.6115918159484863 | None |
| 3 | `c04119` | 0.5779824256896973 | None |
| 4 | `c04117` | 0.5674865245819092 | None |
| 5 | `c04067` | 0.5643413662910461 | None |

### [v2] #158 — local_to_web

**Pregunta:** What share of the total population did the szlachta constitute in 1791?

**Respuesta esperada:** 8%

**Gold:** `c04119`

**Decisión:** web / web (score: 0.7667880058288574)

**Evidencia aceptada:**

Source: Szlachta - Wikipedia
a.^ Estimates of the proportion of szlachta vary widely: 10–12% of the total population of historic Polish–Lithuanian Commonwealth, [146] around 8% [147] of the total population in 1791 (up from 6.6% in the 16th century) [citation needed ] or 6–8%. [110]

Source: Szlachta — Grokipedia
By the late 18th century, the szlachta encompassed roughly 40,000 families sharing about 7,000 coats of arms, constituting 8–12% of the Commonwealth's population—far higher than in Western Europe, where nobility rarely exceeded 1–2%.

**Contexto gold:**

Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However, according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic (mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.) By contrast, the nobilities of other European countries, except for Spain, amounted to a mere 1–3%, however the era of sovereign rules of Polish nobility ended earlier than in other countries (excluding France) yet in 1795 (see: Partitions of Poland), since then their legitimation and future fate depended on legislature and procedures of Russian Empire, Kingdom of Prussia or Habsburg Monarchy. Gradually their privileges were under further limitations to be completely dissolved by March Constitution of Poland in 1921.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04119` | 0.5779824256896973 | 4.41939640045166 |
| 2 | `c04117` | 0.5674865245819092 | -1.0984066724777222 |
| 3 | `c04116` | 0.6521190404891968 | -2.164371967315674 |
| 4 | `c04096` | 0.6115918159484863 | -2.300175666809082 |
| 5 | `c04067` | 0.5643413662910461 | -2.50392484664917 |

### [v1] #195 — web_false_accept

**Pregunta:** What is the square root of a banana?

**Respuesta esperada:** (sin respuesta anotada)

**Gold:** `none`

**Decisión:** web / web (score: 0.6361850500106812)

**Evidencia aceptada:**

Source: What is the square root of a banana? - Answers
Jan 16, 2025 · This is one of those trick questions that math teacher like to ask. I think the most logical solution is: √(abanana) = √(a^4)(n²)b = a²n√b Also banana translates to 226262 in phonics. √(226262) = 475.67

Source: Square root - Wikipedia
Notation for the (principal) square root of x. For example, √ 25 = 5, since 25 = 5 ⋅ 5, or 52 (5 squared). In mathematics, a square root of a number x is a number y such that y 2 = x ${\displaystyle {y}^{2}=x}$; in other words, a number y whose square (the result of multiplying the number by itself, or y y ${\displaystyle y\cdot y}$) is x. [1] For example, 4 and −4 are square roots of 16 ...

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c09371` | 0.40638914704322815 | None |
| 2 | `c08089` | 0.40100598335266113 | None |
| 3 | `c18576` | 0.394442617893219 | None |
| 4 | `c10101` | 0.36000651121139526 | None |
| 5 | `c10550` | 0.3358663022518158 | None |

### [v2] #195 — web_false_accept

**Pregunta:** What is the square root of a banana?

**Respuesta esperada:** (sin respuesta anotada)

**Gold:** `none`

**Decisión:** web / web (score: 0.6361850500106812)

**Evidencia aceptada:**

Source: What is the square root of a banana? - Answers
Jan 16, 2025 · This is one of those trick questions that math teacher like to ask. I think the most logical solution is: √(abanana) = √(a^4)(n²)b = a²n√b Also banana translates to 226262 in phonics. √(226262) = 475.67

Source: Square root - Wikipedia
Notation for the (principal) square root of x. For example, √ 25 = 5, since 25 = 5 ⋅ 5, or 52 (5 squared). In mathematics, a square root of a number x is a number y such that y 2 = x ${\displaystyle {y}^{2}=x}$; in other words, a number y whose square (the result of multiplying the number by itself, or y y ${\displaystyle y\cdot y}$) is x. [1] For example, 4 and −4 are square roots of 16 ...

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c10101` | 0.36000651121139526 | -10.594703674316406 |
| 2 | `c08089` | 0.40100598335266113 | -11.080728530883789 |
| 3 | `c18576` | 0.394442617893219 | -11.174860000610352 |
| 4 | `c09371` | 0.40638914704322815 | -11.271040916442871 |
| 5 | `c10550` | 0.3358663022518158 | -11.346675872802734 |

### [v1] #154 — unnecessary_abstention

**Pregunta:** Which asteroid moon did NASA's DART spacecraft strike in 2022?

**Respuesta esperada:** Dimorphos

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c02702` | 0.5190503597259521 | None |
| 2 | `c02719` | 0.4825742840766907 | None |
| 3 | `c02738` | 0.4605589210987091 | None |
| 4 | `c02737` | 0.45216697454452515 | None |
| 5 | `c02739` | 0.44130462408065796 | None |

### [v2] #154 — unnecessary_abstention

**Pregunta:** Which asteroid moon did NASA's DART spacecraft strike in 2022?

**Respuesta esperada:** Dimorphos

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c02702` | 0.5190503597259521 | -7.3799896240234375 |
| 2 | `c02737` | 0.45216697454452515 | -7.406398296356201 |
| 3 | `c02719` | 0.4825742840766907 | -7.80774450302124 |
| 4 | `c02738` | 0.4605589210987091 | -8.683011054992676 |
| 5 | `c02739` | 0.44130462408065796 | -9.023029327392578 |

### [v1] #244 — unnecessary_abstention

**Pregunta:** Which medicines may also provoke asthma?

**Respuesta esperada:** aspirin and beta blockers

**Gold:** `c12965`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Asthma is thought to be caused by a combination of genetic and environmental factors. Environmental factors include exposure to air pollution and allergens. Other potential triggers include medications such as aspirin and beta blockers. Diagnosis is usually based on the pattern of symptoms, response to therapy over time, and spirometry. Asthma is classified according to the frequency of symptoms, forced expiratory volume in one second (FEV1), and peak expiratory flow rate. It may also be classified as atopic or non-atopic where atopy refers to a predisposition toward developing a type 1 hypersensitivity reaction.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c12966` | 0.6125798225402832 | None |
| 2 | `c12984` | 0.6010184288024902 | None |
| 3 | `c12965` | 0.5582247376441956 | None |
| 4 | `c12968` | 0.5468396544456482 | None |
| 5 | `c07595` | 0.5391219854354858 | None |

### [v2] #244 — wrong_local_context

**Pregunta:** Which medicines may also provoke asthma?

**Respuesta esperada:** aspirin and beta blockers

**Gold:** `c12965`

**Decisión:** local / local (score: 0.6125798225402832)

**Evidencia aceptada:**

There is no cure for asthma. Symptoms can be prevented by avoiding triggers, such as allergens and irritants, and by the use of inhaled corticosteroids. Long-acting beta agonists (LABA) or antileukotriene agents may be used in addition to inhaled corticosteroids if asthma symptoms remain uncontrolled. Treatment of rapidly worsening symptoms is usually with an inhaled short-acting beta-2 agonist such as salbutamol and corticosteroids taken by mouth. In very severe cases, intravenous corticosteroids, magnesium sulfate, and hospitalization may be required.

**Contexto gold:**

Asthma is thought to be caused by a combination of genetic and environmental factors. Environmental factors include exposure to air pollution and allergens. Other potential triggers include medications such as aspirin and beta blockers. Diagnosis is usually based on the pattern of symptoms, response to therapy over time, and spirometry. Asthma is classified according to the frequency of symptoms, forced expiratory volume in one second (FEV1), and peak expiratory flow rate. It may also be classified as atopic or non-atopic where atopy refers to a predisposition toward developing a type 1 hypersensitivity reaction.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c12966` | 0.6125798225402832 | 2.2249650955200195 |
| 2 | `c12965` | 0.5582247376441956 | 0.588329553604126 |
| 3 | `c12984` | 0.6010184288024902 | -2.227473258972168 |
| 4 | `c12968` | 0.5468396544456482 | -3.007512092590332 |
| 5 | `c07595` | 0.5391219854354858 | -4.119362831115723 |

### [v1] #9 — unnecessary_abstention

**Pregunta:** Whom did Darwin help with research into marine invertebrates?

**Respuesta esperada:** Robert Grant

**Gold:** `c11378`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Darwin went to Edinburgh University in 1825 to study medicine. In his second year he neglected his medical studies for natural history and spent four months assisting Robert Grant's research into marine invertebrates. Grant revealed his enthusiasm for the transmutation of species, but Darwin rejected it. Starting in 1827, at Cambridge University, Darwin learnt science as natural theology from botanist John Stevens Henslow, and read Paley, John Herschel and Alexander von Humboldt. Filled with zeal for science, he studied catastrophist geology with Adam Sedgwick.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c11378` | 0.635036826133728 | None |
| 2 | `c11384` | 0.6071746349334717 | None |
| 3 | `c11417` | 0.5723254680633545 | None |
| 4 | `c11380` | 0.5651586055755615 | None |
| 5 | `c11416` | 0.5325262546539307 | None |

### [v2] #9 — local_to_web

**Pregunta:** Whom did Darwin help with research into marine invertebrates?

**Respuesta esperada:** Robert Grant

**Gold:** `c11378`

**Decisión:** web / web (score: 0.70686936378479)

**Evidencia aceptada:**

Source: Charles Darwin and marine biology - Rainbow - 2011 - Marine ...
Jan 28, 2011 · Darwin made his first forays into the world of marine biology as a medical student in Edinburgh from 1825 to 1827. He came under the influence there of the Lamarckian Robert Grant, and developed an understanding of the simple organisation of the early developmental stages of marine invertebrates. Yet Darwin balked at Lamarckian transmutation.

Source: Charles Darwin - Wikipedia
Darwin has been described as one of the most influential figures in human history and was honoured by burial in Westminster Abbey. [8][9] Darwin's early interest in nature led him to neglect his medical education at the University of Edinburgh; instead, he helped Robert Edmond Grant to investigate marine invertebrates.

**Contexto gold:**

Darwin went to Edinburgh University in 1825 to study medicine. In his second year he neglected his medical studies for natural history and spent four months assisting Robert Grant's research into marine invertebrates. Grant revealed his enthusiasm for the transmutation of species, but Darwin rejected it. Starting in 1827, at Cambridge University, Darwin learnt science as natural theology from botanist John Stevens Henslow, and read Paley, John Herschel and Alexander von Humboldt. Filled with zeal for science, he studied catastrophist geology with Adam Sedgwick.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c11378` | 0.635036826133728 | 8.337556838989258 |
| 2 | `c11384` | 0.6071746349334717 | -1.6115829944610596 |
| 3 | `c11380` | 0.5651586055755615 | -4.937745571136475 |
| 4 | `c11417` | 0.5723254680633545 | -6.164353370666504 |
| 5 | `c11416` | 0.5325262546539307 | -8.441232681274414 |

### [v1] #255 — local_to_web

**Pregunta:** What new name did SBVT adopt?

**Respuesta esperada:** Swift Vets and POWs for Truth

**Gold:** `c14573`

**Decisión:** web / web (score: 0.5014503598213196)

**Evidencia aceptada:**

Source: Swift Vets and POWs For Truth - Membership - LiquiSearch
On September 29, 2004, SBVT announced that it was joining forces with a group of American prisoners of war who were held captive by the North Vietnamese during the war to form the new group, "Swift Vets and POWs For Truth".

Source: Swift Vets and POWs for Truth - Wikiwand
On September 29, 2004, SBVT announced that it was joining forces with a group of American prisoners of war who were held captive by the North Vietnamese during the war to form the new group, "Swift Vets and POWs For Truth".

**Contexto gold:**

With the continuing controversy that had surrounded the military service of George W. Bush since the 2000 Presidential election (when he was accused of having used his father's political influence to gain entrance to the Texas Air National Guard, thereby protecting himself from conscription into the United States Army, and possible service in the Vietnam War), John Kerry's contrasting status as a decorated Vietnam War veteran posed a problem for Bush's re-election campaign, which Republicans sought to counter by calling Kerry's war record into question. As the presidential campaign of 2004 developed, approximately 250 members of a group called Swift Boat Veterans for Truth (SBVT, later renamed Swift Vets and POWs for Truth) opposed Kerry's campaign. The group held press conferences, ran ads and endorsed a book questioning Kerry's service record and his military awards. The group included several members of Kerry's unit, such as Larry Thurlow, who commanded a swift boat alongside of Kerry's, and Stephen Gardner, who served on Kerry's boat. The campaign inspired the widely used political pejorative 'swiftboating', to describe an unfair or untrue political attack. Most of Kerry's former crewmates have stated that SBVT's allegations are false.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c14573` | 0.4985622465610504 | None |
| 2 | `c19455` | 0.35865318775177 | None |
| 3 | `c10945` | 0.3515434265136719 | None |
| 4 | `c01872` | 0.34978681802749634 | None |
| 5 | `c05232` | 0.3447415828704834 | None |

### [v2] #255 — local_to_web

**Pregunta:** What new name did SBVT adopt?

**Respuesta esperada:** Swift Vets and POWs for Truth

**Gold:** `c14573`

**Decisión:** web / web (score: 0.50145024061203)

**Evidencia aceptada:**

Source: Swift Vets and POWs For Truth - Membership - LiquiSearch
On September 29, 2004, SBVT announced that it was joining forces with a group of American prisoners of war who were held captive by the North Vietnamese during the war to form the new group, "Swift Vets and POWs For Truth".

Source: Swift Vets and POWs for Truth - Wikiwand
On September 29, 2004, SBVT announced that it was joining forces with a group of American prisoners of war who were held captive by the North Vietnamese during the war to form the new group, "Swift Vets and POWs For Truth".

**Contexto gold:**

With the continuing controversy that had surrounded the military service of George W. Bush since the 2000 Presidential election (when he was accused of having used his father's political influence to gain entrance to the Texas Air National Guard, thereby protecting himself from conscription into the United States Army, and possible service in the Vietnam War), John Kerry's contrasting status as a decorated Vietnam War veteran posed a problem for Bush's re-election campaign, which Republicans sought to counter by calling Kerry's war record into question. As the presidential campaign of 2004 developed, approximately 250 members of a group called Swift Boat Veterans for Truth (SBVT, later renamed Swift Vets and POWs for Truth) opposed Kerry's campaign. The group held press conferences, ran ads and endorsed a book questioning Kerry's service record and his military awards. The group included several members of Kerry's unit, such as Larry Thurlow, who commanded a swift boat alongside of Kerry's, and Stephen Gardner, who served on Kerry's boat. The campaign inspired the widely used political pejorative 'swiftboating', to describe an unfair or untrue political attack. Most of Kerry's former crewmates have stated that SBVT's allegations are false.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c14573` | 0.4985622465610504 | -2.1399788856506348 |
| 2 | `c19455` | 0.35865318775177 | -5.388762474060059 |
| 3 | `c10945` | 0.3515434265136719 | -8.427264213562012 |
| 4 | `c05232` | 0.3447415828704834 | -9.208014488220215 |
| 5 | `c01872` | 0.34978681802749634 | -10.636995315551758 |

### [v1] #249 — wrong_local_context

**Pregunta:** What caused damage to Westminster Abbey on 15 November 1940?

**Respuesta esperada:** the Blitz

**Gold:** `c03593`

**Decisión:** local / local (score: 0.6117501258850098)

**Evidencia aceptada:**

The last major attack on London was on 10/11 May 1941, on which the Luftwaffe flew 571 sorties and dropped 800 tonnes of bombs. This caused more than 2,000 fires. 1,436 people were killed and 1,792 seriously injured, which affected morale badly. Another raid was carried out on 11/12 May 1941. Westminster Abbey and the Law Courts were damaged, while the Chamber of the House of Commons was destroyed. One-third of London's streets were impassable. All but one railway station line was blocked for several weeks. This raid was significant, as 63 German fighters were sent with the bombers, indicating the growing effectiveness of RAF night fighter defences.

**Contexto gold:**

Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster suffered minor damage during the Blitz on 15 November 1940.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c15427` | 0.6117501258850098 | None |
| 2 | `c15425` | 0.556176483631134 | None |
| 3 | `c15402` | 0.5386890172958374 | None |
| 4 | `c03593` | 0.5348504781723022 | None |
| 5 | `c15397` | 0.5285083055496216 | None |

### [v2] #249 — unnecessary_abstention

**Pregunta:** What caused damage to Westminster Abbey on 15 November 1940?

**Respuesta esperada:** the Blitz

**Gold:** `c03593`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster suffered minor damage during the Blitz on 15 November 1940.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c03593` | 0.5348504781723022 | 6.6290693283081055 |
| 2 | `c15427` | 0.6117501258850098 | 2.5953145027160645 |
| 3 | `c15402` | 0.5386890172958374 | 0.0048551782965660095 |
| 4 | `c15397` | 0.5285083055496216 | -3.269117832183838 |
| 5 | `c15425` | 0.556176483631134 | -4.001516342163086 |

### [v1] #309 — unnecessary_abstention

**Pregunta:** Which word was named Cambridge Dictionary's Word of the Year for 2024?

**Respuesta esperada:** Manifest

**Gold:** `none`

**Decisión:** none / no_reliable_context (score: 0.0)

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c05883` | 0.4934983253479004 | None |
| 2 | `c07334` | 0.4462428689002991 | None |
| 3 | `c07284` | 0.42345288395881653 | None |
| 4 | `c06004` | 0.4198128283023834 | None |
| 5 | `c07267` | 0.39391905069351196 | None |

### [v1] #223 — local_to_web

**Pregunta:** Which high-end electronics line launched by Dell failed to compete with Apple products?

**Respuesta esperada:** XPS

**Gold:** `c07191`

**Decisión:** web / web (score: 0.6993716955184937)

**Evidencia aceptada:**

Source: Dell Defends Its Apple-Sounding Rebrand, New PC Brand NamesDell Wants To Be the Apple of Windows, Adopts 'Pro' and 'Pro ...How we got here | Dell USAIt took guts for Dell to admit its mistake, here's how XPS ...
Jan 7, 2025 · Dell announced at a press briefing that it is streamlining its PC product line into three categories—with names identical to what Apple uses for iPhones. Jan 7, 2025 · While the Pro Max lineup will undoubtedly include laptops capable of gaming, Dell will keep its distinct Alienware brand for high-end gaming gear. The shared history of significant moments and breakthroughs shows how our companies came together to create Dell Technologies. Jan 8, 2026 · Last year Dell killed off its iconic XPS line of PCs. Now at CES 2026, Dell has admitted it made and mistake and here's what they are doing to fix things.

Source: Dell wants to compete with Apple and 'make the PC cool again ...
Oct 14, 2015 · The company hopes that its XPS line of computers, which delivers higher-end features and extra power at a reduced price, can topple Apple.

**Contexto gold:**

The release of Apple's iPad tablet computer had a negative impact on Dell and other major PC vendors, as consumers switched away from desktop and laptop PCs. Dell's own mobility division has not managed success with developing smartphones or tablets, whether running Windows or Google Android. The Dell Streak was a failure commercially and critically due to its outdated OS, numerous bugs, and low resolution screen. InfoWorld suggested that Dell and other OEMs saw tablets as a short-term, low-investment opportunity running Google Android, an approach that neglected user interface and failed to gain long term market traction with consumers. Dell has responded by pushing higher-end PCs, such as the XPS line of notebooks, which do not compete with the Apple iPad and Kindle Fire tablets. The growing popularity of smartphones and tablet computers instead of PCs drove Dell's consumer segment to an operating loss in Q3 2012. In December 2012, Dell suffered its first decline in holiday sales in five years, despite the introduction of Windows 8.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c07191` | 0.6110730767250061 | None |
| 2 | `c07180` | 0.5866445899009705 | None |
| 3 | `c07169` | 0.5856048464775085 | None |
| 4 | `c07163` | 0.5671514272689819 | None |
| 5 | `c07171` | 0.5561048984527588 | None |

### [v1] #111 — web_false_accept

**Pregunta:** The second one.

**Respuesta esperada:** (sin respuesta anotada)

**Gold:** `none`

**Decisión:** web / web (score: 0.49623554944992065)

**Evidencia aceptada:**

Source: the second one | Meaning, Grammar Guide & Usage Examples ...
Learn the meaning and correct usage of "the second one". Our guide provides clear grammar rules and real-world examples from authoritative sources to help you write with confidence.

Source: the second one or the second? - TextRanch
Aug 1, 2024 · Learn the correct usage of "the second one" and "the second" in English. Discover differences, examples, alternatives and tips for choosing the right phrase.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c00840` | 0.27828606963157654 | None |
| 2 | `c03087` | 0.26403385400772095 | None |
| 3 | `c14749` | 0.24842572212219238 | None |
| 4 | `c01729` | 0.24282532930374146 | None |
| 5 | `c05564` | 0.23927222192287445 | None |

### [v1] #1 — unnecessary_abstention

**Pregunta:** Who wrote that Baptists called themselves "the Christians commonly—though falsely—called Anabaptists"?

**Respuesta esperada:** McBeth

**Gold:** `c11209`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Smyth, convinced that his self-baptism was invalid, applied with the Mennonites for membership. He died while waiting for membership, and some of his followers became Mennonites. Thomas Helwys and others kept their baptism and their Baptist commitments. The modern Baptist denomination is an outgrowth of Smyth's movement. Baptists rejected the name Anabaptist when they were called that by opponents in derision. McBeth writes that as late as the 18th century, many Baptists referred to themselves as "the Christians commonly—though falsely—called Anabaptists."

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c11209` | 0.6671646237373352 | None |
| 2 | `c11205` | 0.6585146188735962 | None |
| 3 | `c17923` | 0.6426749229431152 | None |
| 4 | `c11211` | 0.6418299674987793 | None |
| 5 | `c02060` | 0.5373039841651917 | None |

### [v2] #1 — local_to_web

**Pregunta:** Who wrote that Baptists called themselves "the Christians commonly—though falsely—called Anabaptists"?

**Respuesta esperada:** McBeth

**Gold:** `c11209`

**Decisión:** web / web (score: 0.8786860108375549)

**Evidencia aceptada:**

Source: Baptists rejected the name Anabaptist when they were called ...
Jan 11, 2016 · Baptists rejected the name Anabaptist when they were called that by opponents in derision. McBeth writes that as late as the 18th century, many Baptists referred to themselves as "the Christians commonly—though falsely—called Anabaptists."

Source: Short History of the Baptists - reformedreader.org
In the first Confession of Faith issued by the Particular Baptists in 1644, the churches that published the document described themselves "as commonly (but unjustly) called Anabaptists."

**Contexto gold:**

Smyth, convinced that his self-baptism was invalid, applied with the Mennonites for membership. He died while waiting for membership, and some of his followers became Mennonites. Thomas Helwys and others kept their baptism and their Baptist commitments. The modern Baptist denomination is an outgrowth of Smyth's movement. Baptists rejected the name Anabaptist when they were called that by opponents in derision. McBeth writes that as late as the 18th century, many Baptists referred to themselves as "the Christians commonly—though falsely—called Anabaptists."

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c11209` | 0.6671646237373352 | 7.936221599578857 |
| 2 | `c11211` | 0.6418299674987793 | 3.2772836685180664 |
| 3 | `c17923` | 0.6426749229431152 | 1.071921467781067 |
| 4 | `c11205` | 0.6585146188735962 | -0.36775845289230347 |
| 5 | `c02060` | 0.5373039841651917 | -3.8212931156158447 |

### [v1] #251 — local_to_web

**Pregunta:** What was Brian May and Roger Taylor's pre-Queen band called?

**Respuesta esperada:** Smile

**Gold:** `c09106`

**Decisión:** web / web (score: 0.7040916681289673)

**Evidencia aceptada:**

Source: The History of Smile: The Band That Set the Stage for Queen
Nov 5, 2018 · Before they found Freddie Mercury, Queen members Brian May and Roger Taylor were in a trio called Smile.

Source: Before Queen: Inside Brian May and Roger Taylor's First Band ...
Aug 18, 2019 · The formation of a band called ‘Smile’ Smile was the first band of original Queen members guitarist Brian May, and drummer Roger Taylor.

**Contexto gold:**

Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie" Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested "Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975 which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early 1980s, Queen were one of the biggest stadium rock bands in the world. Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best. In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together, including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the late Mercury.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c09139` | 0.6885350942611694 | None |
| 2 | `c09141` | 0.6670960187911987 | None |
| 3 | `c09152` | 0.6515481472015381 | None |
| 4 | `c09106` | 0.6414536237716675 | None |
| 5 | `c09162` | 0.6349741220474243 | None |

### [v2] #251 — local_to_web

**Pregunta:** What was Brian May and Roger Taylor's pre-Queen band called?

**Respuesta esperada:** Smile

**Gold:** `c09106`

**Decisión:** web / web (score: 0.7040917873382568)

**Evidencia aceptada:**

Source: The History of Smile: The Band That Set the Stage for Queen
Nov 5, 2018 · Before they found Freddie Mercury, Queen members Brian May and Roger Taylor were in a trio called Smile.

Source: Before Queen: Inside Brian May and Roger Taylor's First Band ...
Aug 18, 2019 · The formation of a band called ‘Smile’ Smile was the first band of original Queen members guitarist Brian May, and drummer Roger Taylor.

**Contexto gold:**

Before forming Queen, Brian May and Roger Taylor had played together in a band named Smile. Freddie Mercury (then known by his birth name of Farrokh "Freddie" Bulsara) was a fan of Smile and encouraged them to experiment with more elaborate stage and recording techniques. Mercury joined the band in 1970, suggested "Queen" as a new band name, and adopted his familiar stage name. John Deacon was recruited prior to recording their eponymous debut album in 1973. Queen first charted in the UK with their second album, Queen II, in 1974, but it was the release of Sheer Heart Attack later that year and A Night at the Opera in 1975 which brought them international success. The latter featured "Bohemian Rhapsody", which stayed at number one in the UK for nine weeks and popularised the music video. Their 1977 album, News of the World, contained "We Will Rock You" and "We Are the Champions", which have become anthems at sporting events. By the early 1980s, Queen were one of the biggest stadium rock bands in the world. Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best. In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together, including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the late Mercury.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c09106` | 0.6414536237716675 | 6.553741455078125 |
| 2 | `c09139` | 0.6885350942611694 | 6.494702339172363 |
| 3 | `c09141` | 0.6670960187911987 | 5.525107383728027 |
| 4 | `c09162` | 0.6349741220474243 | 5.250702857971191 |
| 5 | `c09152` | 0.6515481472015381 | 4.3245849609375 |

### [v1] #256 — local_to_web

**Pregunta:** Which modern technologies saw their first use during the Crimean War?

**Respuesta esperada:** explosive naval shells, railways, and telegraphs

**Gold:** `c10403`

**Decisión:** web / web (score: 0.7439358234405518)

**Evidencia aceptada:**

Source: Crimean War - WikipediaThe Crimean War as a technological enterprise - PMCCrimean War - JMG HistoryThe Crimean War as a technological enterprise - ResearchGateThe Crimean War - U.S. National Park Service
The Crimean War also saw the first tactical use of railways and other modern inventions, such as the electric telegraph, with the first "live" war reporting by Russell. Abstract Discussions of the Crimean War (1853–56) often emphasize its leaders’ military and political incompetence and logistic failures, which led to heavy losses both on the battlefield and to disease. This portrayal ignores the significant entrepreneurial and technological novelties that emerged from the war. Begun and fought for the most part along traditional lines, the Crimean War ... The Crimean War was therefore the first truly ‘modern’ war, essentially because it was the proving ground for a range of products of the first great Industrial Revolution that had transformed Britain into the ‘workshop of the world’. Feb 1, 2017 · Begun and fought for the most part along traditional lines, the Crimean War became a stage for the display of innovative technologies ranging from telegraphy to photography, railways to steamships ... The Crimean War was one of the first truly modern wars. New technologies, such as railways, telegraphs, and steamships, which did not exist during the Napoleonic Wars enabled the combatants to rapidly deploy forces into numerous theaters of combat.

Source: Crimea - the first modern war | Engineering and Technology ...
Oct 14, 2013 · "Nearly all the military technology used during the First World War was either introduced or foreshadowed during the Crimean War," Guetzo says. "Small underwater mines, became big underwater mines and, by the 1860s, torpedoes." By the 1880s, steel warships powered by double-expansion steam engines meant the end of sail rigs.

**Contexto gold:**

The Crimean War was one of the first conflicts to use modern technologies such as explosive naval shells, railways, and telegraphs.(Preface) The war was one of the first to be documented extensively in written reports and photographs. As the legend of the "Charge of the Light Brigade" demonstrates, the war quickly became an iconic symbol of logistical, medical and tactical failures and mismanagement. The reaction in the UK was a demand for professionalization, most famously achieved by Florence Nightingale, who gained worldwide attention for pioneering modern nursing while treating the wounded.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c10403` | 0.664266049861908 | None |
| 2 | `c10459` | 0.6363526582717896 | None |
| 3 | `c20073` | 0.5716865062713623 | None |
| 4 | `c09846` | 0.49743086099624634 | None |
| 5 | `c04827` | 0.4960538148880005 | None |

### [v2] #256 — unnecessary_abstention

**Pregunta:** Which modern technologies saw their first use during the Crimean War?

**Respuesta esperada:** explosive naval shells, railways, and telegraphs

**Gold:** `c10403`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

The Crimean War was one of the first conflicts to use modern technologies such as explosive naval shells, railways, and telegraphs.(Preface) The war was one of the first to be documented extensively in written reports and photographs. As the legend of the "Charge of the Light Brigade" demonstrates, the war quickly became an iconic symbol of logistical, medical and tactical failures and mismanagement. The reaction in the UK was a demand for professionalization, most famously achieved by Florence Nightingale, who gained worldwide attention for pioneering modern nursing while treating the wounded.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c10403` | 0.664266049861908 | 8.118538856506348 |
| 2 | `c10459` | 0.6363526582717896 | 7.602129936218262 |
| 3 | `c20073` | 0.5716865062713623 | -4.356851100921631 |
| 4 | `c04827` | 0.4960538148880005 | -6.0814361572265625 |
| 5 | `c09846` | 0.49743086099624634 | -7.053956508636475 |

### [v1] #40 — unnecessary_abstention

**Pregunta:** What practice is followed by the She ethnic minority in Zhejiang?

**Respuesta esperada:** She shamanism

**Gold:** `c04550`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang. Another religion present in the province is She shamanism (practiced by She ethnic minority).

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04550` | 0.561674177646637 | None |
| 2 | `c04546` | 0.5159242749214172 | None |
| 3 | `c04547` | 0.5037500262260437 | None |
| 4 | `c04530` | 0.4983154833316803 | None |
| 5 | `c04548` | 0.4943423271179199 | None |

### [v2] #40 — unnecessary_abstention

**Pregunta:** What practice is followed by the She ethnic minority in Zhejiang?

**Respuesta esperada:** She shamanism

**Gold:** `c04550`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang. Another religion present in the province is She shamanism (practiced by She ethnic minority).

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c04550` | 0.561674177646637 | 5.804811477661133 |
| 2 | `c04546` | 0.5159242749214172 | -0.9861180186271667 |
| 3 | `c04547` | 0.5037500262260437 | -1.3730652332305908 |
| 4 | `c04548` | 0.4943423271179199 | -2.130629539489746 |
| 5 | `c04530` | 0.4983154833316803 | -4.091326713562012 |

### [v2] #134 — web_false_accept

**Pregunta:** Which of the following?

**Respuesta esperada:** (sin respuesta anotada)

**Gold:** `none`

**Decisión:** web / web (score: 0.5636828541755676)

**Evidencia aceptada:**

Source: "Which Of The Following" - Complete Usage Guide (+Examples)
Learn the meaning, grammar, and examples of "which of the following" as a multiple-choice question. Find out the difference between "which of the following" and "which of the below", and how to use synonyms and plural forms.

Source: which one of the following | Meaning, Grammar Guide & Usage ...
Learn the meaning and correct usage of "which one of the following". Our guide provides clear grammar rules and real-world examples from authoritative sources to help you write with confidence.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c00840` | 0.28325188159942627 | -4.296948432922363 |
| 2 | `c02602` | 0.26182234287261963 | -4.524661540985107 |
| 3 | `c00805` | 0.2838123142719269 | -5.0496826171875 |
| 4 | `c00841` | 0.2921171188354492 | -6.083029747009277 |
| 5 | `c05564` | 0.26310989260673523 | -6.445799350738525 |

### [v1] #114 — unnecessary_abstention

**Pregunta:** Which classic title was initially available through Xbox Live Arcade?

**Respuesta esperada:** Ms. Pac-Man

**Gold:** `c06035`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Xbox Live Arcade is an online service operated by Microsoft that is used to distribute downloadable video games to Xbox and Xbox 360 owners. In addition to classic arcade games such as Ms. Pac-Man, the service offers some new original games like Assault Heroes. The Xbox Live Arcade also features games from other consoles, such as the PlayStation game Castlevania: Symphony of the Night and PC games such as Zuma. The service was first launched on November 3, 2004, using a DVD to load, and offered games for about US$5 to $15. Items are purchased using Microsoft Points, a proprietary currency used to reduce credit card transaction charges. On November 22, 2005, Xbox Live Arcade was re-launched with the release of the Xbox 360, in which it was now integrated with the Xbox 360's dashboard. The games are generally aimed toward more casual gamers; examples of the more popular titles are Geometry Wars, Street Fighter II' Hyper Fighting, and Uno. On March 24, 2010, Microsoft introduced the Game Room to Xbox Live. Game Room is a gaming service for Xbox 360 and Microsoft Windows that lets players compete in classic arcade and console games in a virtual arcade.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c06035` | 0.5988290309906006 | None |
| 2 | `c03475` | 0.5400606393814087 | None |
| 3 | `c07337` | 0.47981610894203186 | None |
| 4 | `c12838` | 0.4736837148666382 | None |
| 5 | `c06032` | 0.4665846824645996 | None |

### [v2] #114 — unnecessary_abstention

**Pregunta:** Which classic title was initially available through Xbox Live Arcade?

**Respuesta esperada:** Ms. Pac-Man

**Gold:** `c06035`

**Decisión:** none / no_reliable_context (score: 0.0)

**Contexto gold:**

Xbox Live Arcade is an online service operated by Microsoft that is used to distribute downloadable video games to Xbox and Xbox 360 owners. In addition to classic arcade games such as Ms. Pac-Man, the service offers some new original games like Assault Heroes. The Xbox Live Arcade also features games from other consoles, such as the PlayStation game Castlevania: Symphony of the Night and PC games such as Zuma. The service was first launched on November 3, 2004, using a DVD to load, and offered games for about US$5 to $15. Items are purchased using Microsoft Points, a proprietary currency used to reduce credit card transaction charges. On November 22, 2005, Xbox Live Arcade was re-launched with the release of the Xbox 360, in which it was now integrated with the Xbox 360's dashboard. The games are generally aimed toward more casual gamers; examples of the more popular titles are Geometry Wars, Street Fighter II' Hyper Fighting, and Uno. On March 24, 2010, Microsoft introduced the Game Room to Xbox Live. Game Room is a gaming service for Xbox 360 and Microsoft Windows that lets players compete in classic arcade and console games in a virtual arcade.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c06035` | 0.5988290309906006 | 5.721487998962402 |
| 2 | `c06032` | 0.4665846824645996 | -3.09509015083313 |
| 3 | `c12838` | 0.4736837148666382 | -6.302150249481201 |
| 4 | `c03475` | 0.5400606393814087 | -7.6149420738220215 |
| 5 | `c07337` | 0.47981610894203186 | -8.083145141601562 |

### [v1] #200 — local_to_web

**Pregunta:** Who was the earliest Western translator of One Thousand and One Nights?

**Respuesta esperada:** Antoine Galland

**Gold:** `c16574`

**Decisión:** web / web (score: 0.6999533176422119)

**Evidencia aceptada:**

Source: Translations of One Thousand and One Nights - Wikipedia
Translations of One Thousand and One Nights Translations of One Thousand and One Nights have been made into most of the world's major languages. [1] They include the French translation by Antoine Galland (titled Les mille et une nuits, finished in 1717).

Source: Antoine Galland | Translator, Orientalist, Archaeologist ...Translations of A Thousand and One Nights - Blog - Leeds ...The Arabian Nights in European Literature - An AnthologyANTOINE GALLAND - University of KentA very short history of One Thousand and One Nights
The Thousand and One Nights, collection of largely Middle Eastern and Indian stories of uncertain date and authorship. Its tales of Aladdin, Ali Baba, and Sindbad the Sailor have almost become part of Western folklore, though these were added to the collection only in the 18th century in European adaptations. Apr 22, 2015 · The Arabian Nights’ Entertainments (1706-21) is the very first translation in English of A Thousand and One Nights. It was translated fro... Introduction. In the years 1704-1717 the French orientalist Antoine Galland published his translation of an Arabic collection of tales called the Thousand and one nights. It was the first translation of this work in a European language and it was an instant success: Galand’s Mille et une nuit conquered the French audience and was soon translated into the main European languages. The ... Antoine Galland (1646-1715) was a French orientalist and classic scholar, who became famous for his translation of the Thousand and one nights, the first translation ever, published between 1704-1717 in 12/14 volumes. This translation, Les mille et une nuit, was soon re-translated in other European ... Jan 11, 2023 · It was in the eighteenth century, with the work of the French orientalist, Antoine Galland and the Syrian Christian, Hanna Diyab, that the first full-scale translation of the One Thousand and One Nights took place. Between 1704-1717, Galland rendered the Alf Layla wa Layla into French as Les Mille et Une Nuits.

**Contexto gold:**

The best known work of fiction from the Islamic world is One Thousand and One Nights (In Persian: hezār-o-yek šab > Arabic: ʔalf-layl-at-wa-l’-layla= One thousand Night and (one) Night) or *Arabian Nights, a name invented by early Western translators, which is a compilation of folk tales from Sanskrit, Persian, and later Arabian fables. The original concept is derived from a pre-Islamic Persian prototype Hezār Afsān (Thousand Fables) that relied on particular Indian elements. It reached its final form by the 14th century; the number and type of tales have varied from one manuscript to another. All Arabian fantasy tales tend to be called Arabian Nights stories when translated into English, regardless of whether they appear in The Book of One Thousand and One Nights or not. This work has been very influential in the West since it was translated in the 18th century, first by Antoine Galland. Imitations were written, especially in France. Various characters from this epic have themselves become cultural icons in Western culture, such as Aladdin, Sinbad the Sailor and Ali Baba.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c16574` | 0.5885093808174133 | None |
| 2 | `c16939` | 0.5419870615005493 | None |
| 3 | `c16932` | 0.49091392755508423 | None |
| 4 | `c15601` | 0.4778183698654175 | None |
| 5 | `c16934` | 0.47022879123687744 | None |

### [v2] #200 — local_to_web

**Pregunta:** Who was the earliest Western translator of One Thousand and One Nights?

**Respuesta esperada:** Antoine Galland

**Gold:** `c16574`

**Decisión:** web / web (score: 0.6999533176422119)

**Evidencia aceptada:**

Source: Translations of One Thousand and One Nights - Wikipedia
Translations of One Thousand and One Nights Translations of One Thousand and One Nights have been made into most of the world's major languages. [1] They include the French translation by Antoine Galland (titled Les mille et une nuits, finished in 1717).

Source: Antoine Galland | Translator, Orientalist, Archaeologist ...Translations of A Thousand and One Nights - Blog - Leeds ...The Arabian Nights in European Literature - An AnthologyANTOINE GALLAND - University of KentA very short history of One Thousand and One Nights
The Thousand and One Nights, collection of largely Middle Eastern and Indian stories of uncertain date and authorship. Its tales of Aladdin, Ali Baba, and Sindbad the Sailor have almost become part of Western folklore, though these were added to the collection only in the 18th century in European adaptations. Apr 22, 2015 · The Arabian Nights’ Entertainments (1706-21) is the very first translation in English of A Thousand and One Nights. It was translated fro... Introduction. In the years 1704-1717 the French orientalist Antoine Galland published his translation of an Arabic collection of tales called the Thousand and one nights. It was the first translation of this work in a European language and it was an instant success: Galand’s Mille et une nuit conquered the French audience and was soon translated into the main European languages. The ... Antoine Galland (1646-1715) was a French orientalist and classic scholar, who became famous for his translation of the Thousand and one nights, the first translation ever, published between 1704-1717 in 12/14 volumes. This translation, Les mille et une nuit, was soon re-translated in other European ... Jan 11, 2023 · It was in the eighteenth century, with the work of the French orientalist, Antoine Galland and the Syrian Christian, Hanna Diyab, that the first full-scale translation of the One Thousand and One Nights took place. Between 1704-1717, Galland rendered the Alf Layla wa Layla into French as Les Mille et Une Nuits.

**Contexto gold:**

The best known work of fiction from the Islamic world is One Thousand and One Nights (In Persian: hezār-o-yek šab > Arabic: ʔalf-layl-at-wa-l’-layla= One thousand Night and (one) Night) or *Arabian Nights, a name invented by early Western translators, which is a compilation of folk tales from Sanskrit, Persian, and later Arabian fables. The original concept is derived from a pre-Islamic Persian prototype Hezār Afsān (Thousand Fables) that relied on particular Indian elements. It reached its final form by the 14th century; the number and type of tales have varied from one manuscript to another. All Arabian fantasy tales tend to be called Arabian Nights stories when translated into English, regardless of whether they appear in The Book of One Thousand and One Nights or not. This work has been very influential in the West since it was translated in the 18th century, first by Antoine Galland. Imitations were written, especially in France. Various characters from this epic have themselves become cultural icons in Western culture, such as Aladdin, Sinbad the Sailor and Ali Baba.

**Top contextos locales:**

| Rank | Context ID | Bi-Encoder | Cross-Encoder |
|---:|---|---:|---:|
| 1 | `c16574` | 0.5885093808174133 | 6.086118221282959 |
| 2 | `c15601` | 0.4778183698654175 | 0.0015393421053886414 |
| 3 | `c16939` | 0.5419870615005493 | -1.2466717958450317 |
| 4 | `c16932` | 0.49091392755508423 | -2.786116361618042 |
| 5 | `c16934` | 0.47022879123687744 | -9.619661331176758 |
