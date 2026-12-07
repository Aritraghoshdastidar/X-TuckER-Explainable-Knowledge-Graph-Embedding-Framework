# Explanation cards — FB15k-237 / tucker

First 2: high head reliance; last 2: low head reliance (prediction driven by priors/popularity).

### (27th United States Congress, district represented, ?)  →  **Virginia**
- **Prediction:** Virginia is ranked 1st with probability 0.65 (logit +0.64 = head-specific +6.12 + relation→tail prior +2.69 + popularity of Virginia -8.18; exact).
- **Is this about 27th United States Congress?** 36% of the evidence is specific to 27th United States Congress, 16% is a general 'district represented → Virginia' prior and 48% is the overall popularity of Virginia. Without the head-specific part Virginia would drop to rank 4.
- **Why Virginia rather than Florida?** The gap of +3.24 logits splits into +2.52 head-specific, +0.94 prior and -0.22 popularity.
- **Supporting facts about 27th United States Congress (DAR):** (27th United States Congress, district represented, Georgia); (27th United States Congress, district represented, South Carolina); (27th United States Congress, district represented, Maryland).
- **Latent factors carrying the head-specific evidence:** factor 170 [inverse of nutrient, inverse of form of government, inverse of film distribution medium] +0.45; factor 149 [team, partially contains, inverse of influenced by] +0.43; factor 138 [inverse of team, inverse of team, athlete] +0.37.

### (41st Annual Grammy Awards, inverse of ceremony, ?)  →  **Grammy Award for Best Traditional Pop Vocal Album**
- **Prediction:** Grammy Award for Best Traditional Pop Vocal Album is ranked 1st with probability 0.68 (logit +0.76 = head-specific +8.28 + relation→tail prior +1.56 + popularity of Grammy Award for Best Traditional Pop Vocal Album -9.08; exact).
- **Is this about 41st Annual Grammy Awards?** 44% of the evidence is specific to 41st Annual Grammy Awards, 8% is a general 'inverse of ceremony → Grammy Award for Best Traditional Pop Vocal Album' prior and 48% is the overall popularity of Grammy Award for Best Traditional Pop Vocal Album. Without the head-specific part Grammy Award for Best Traditional Pop Vocal Album would drop to rank 50.
- **Why Grammy Award for Best Traditional Pop Vocal Album rather than Grammy Award for Best Pop Instrumental Album?** The gap of +0.61 logits splits into +0.00 head-specific, +0.90 prior and -0.29 popularity.
- **Supporting facts about 41st Annual Grammy Awards (DAR):** (41st Annual Grammy Awards, inverse of ceremony, Grammy Award for Best Pop Vocal Album); (41st Annual Grammy Awards, inverse of ceremony, Grammy Award for Best Pop Collaboration with Vocals); (41st Annual Grammy Awards, inverse of ceremony, Grammy Award for Record of the Year).
- **Latent factors carrying the head-specific evidence:** factor 139 [inverse of genre, religion, inverse of category of] +0.36; factor 51 [inverse of ceremony, service location, inverse of citytown] +0.35; factor 184 [inverse of current club, symptom of, inverse of risk factors] +0.34.

### (David Rasche, profession, ?)  →  **Actor-GB**
- **Prediction:** Actor-GB is ranked 1st with probability 0.34 (logit -0.64 = head-specific -0.85 + relation→tail prior +7.49 + popularity of Actor-GB -7.28; exact).
- **Is this about David Rasche?** 5% of the evidence is specific to David Rasche, 48% is a general 'profession → Actor-GB' prior and 47% is the overall popularity of Actor-GB. Without any information about David Rasche the model would *still* rank Actor-GB first — this prediction is essentially not about David Rasche.
- **Why Actor-GB rather than Screenwriter?** The gap of +1.85 logits splits into -1.34 head-specific, +2.32 prior and +0.87 popularity.
- **Supporting facts about David Rasche (DAR):** (David Rasche, type of union, Marriage); (David Rasche, gender, Male); (David Rasche, place of birth, St. Louis).
- **Latent factors carrying the head-specific evidence:** factor 193 [inverse of symptom of, inverse of team, currency] +0.24; factor 180 [religion, nutrient, inverse of colors] +0.23; factor 189 [inverse of cast members, cast members, inverse of participating countries] -0.16.

### (Who Framed Roger Rabbit, region, ?)  →  **United Kingdom**
- **Prediction:** United Kingdom is ranked 1st with probability 0.40 (logit -0.42 = head-specific -1.33 + relation→tail prior +7.47 + popularity of United Kingdom -6.56; exact).
- **Is this about Who Framed Roger Rabbit?** 9% of the evidence is specific to Who Framed Roger Rabbit, 49% is a general 'region → United Kingdom' prior and 43% is the overall popularity of United Kingdom. Without any information about Who Framed Roger Rabbit the model would *still* rank United Kingdom first — this prediction is essentially not about Who Framed Roger Rabbit.
- **Why United Kingdom rather than United States of America?** The gap of +2.02 logits splits into -0.46 head-specific, +3.76 prior and -1.28 popularity.
- **Supporting facts about Who Framed Roger Rabbit (DAR):** (Who Framed Roger Rabbit, currency, United States Dollar); (Who Framed Roger Rabbit, language, English Language); (Who Framed Roger Rabbit, country, United States of America).
- **Latent factors carrying the head-specific evidence:** factor 98 [region, mode of transportation, time zones] +0.33; factor 114 [inverse of team, award winner, team] -0.32; factor 119 [major field of study, inverse of disciplines or subjects, inverse of school] -0.22.

