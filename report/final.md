---
title: "Overreaction on the Court? A Behavioral Model of How Polymarket Bettors Price In-Game NBA Momentum"
subtitle: "CSE 163 Final Project Report"
author: "Anand Nachnani · <https://github.com/anandnachnani-byte/NBA>"
date: "December 2026"
fontsize: 11pt
linestretch: 1.3
geometry: margin=1in
colorlinks: true
header-includes:
  - \renewcommand{\texttt}[1]{\textrm{#1}}
  - \usepackage{float}
  - \floatplacement{figure}{htbp}
  - \usepackage{caption}
  - \captionsetup{skip=2pt}
  - \usepackage{titling}
  - \setlength{\droptitle}{-4em}
  - \usepackage{needspace}
  - \usepackage{enumitem}
  - \setlist{itemsep=1pt,topsep=2pt,leftmargin=*}
---

# 1. Title and Author

**Overreaction on the Court? A Behavioral Model of How Polymarket Bettors Price In-Game NBA Momentum**, by Anand Nachnani. The code, tests, a 10-game data sample, and every figure in this report are in my public repository: <https://github.com/anandnachnani-byte/NBA>. The `README.md` explains how to reproduce every number.

# 2. Summary of Questions and Results

I compare how much the Polymarket price moves after an NBA scoring run (at least 8-0 within 3 game-minutes) with how much a statistical win-probability model says it should move. The gap between the two measures bettor behavior.

1. **Immediate reaction.** Does the price move more or less than the model after a run?
   *Answer:* Neither by much. The market's average reaction (0.866 log-odds) almost equals the model's (0.858). The ordinary regression slope is 0.88, but most of that gap comes from noise in my benchmark; an instrumental-variable estimate is 0.94, and I cannot reject a slope of 1. Bettors do **not** overreact to runs.
2. **Reversion vs. momentum.** In the 10 minutes after a run, does the price drift back toward the model or keep moving?
   *Answer:* It keeps moving slightly in the runner's direction. The drift after runs is 0.031 log-odds larger than at random moments (95% CI 0.012 to 0.049). This is a small momentum effect, not the reversion an overreaction would cause.
3. **Context.** Does the reaction depend on the quarter, the runner's pregame role, or trading volume?
   *Answer:* Not significantly as a group (joint test $p = 0.14$). The one pattern worth noting is that fourth-quarter runs move the market a little less than the model ($\beta = 0.86$).
4. **Economic significance.** Would buying the team that got run on and selling 10 minutes later make money after the spread?
   *Answer:* No. Before costs, the average return is $+0.5\%$ and not different from zero. A 1-cent spread turns it into $-3.7\%$, and a 2-cent spread into $-7.6\%$.

# 3. Motivation

Prediction markets like Polymarket are more and more often quoted as real-time forecasts, and live sports markets are some of the most heavily traded. However, it is still an open question whether these prices are accurate while the game is being played. Behavioral finance has shown that people tend to overreact to recent and vivid information (De Bondt and Thaler, 1985), and belief in the "hot hand" is one famous example (Gilovich, Vallone, and Tversky, 1985). An NBA scoring run is a near-perfect natural experiment. It is loud and emotional, but a 10-0 run in the first quarter changes the true win probability much less than most fans feel it does.

The answers matter because they test whether a crowd of bettors processes new information rationally, which is a core question of market efficiency (Wolfers and Zitzewitz, 2004). They also tell fans how much to trust live odds. Finally, I am working toward a career in quantitative finance, and how fast and how accurately prices take in new information is the same question asked in stock markets, where both overreaction and slow "underreaction" have been documented (Hong and Stein, 1999). The difference is that in a basketball game, the "news" is clean, timestamped, and public. Croxson and Reade (2014) used the same idea with goals in soccer betting markets and found that prices update almost instantly; my project asks whether a newer, crypto-based market does the same for a softer kind of news.

# 4. Dataset

This project uses three real, public sources that need no account or API key. `fetch_data.py` caches every response as Parquet in `data/raw/` (not committed because of its size), and a 10-game sample in the same layout is committed in `data/sample/`.

- **Polymarket Gamma API** (<https://gamma-api.polymarket.com/events>) is the catalog of markets. I page through every closed NBA event and keep each game's moneyline market, with its outcomes, token IDs, trading volume, and game start time (1,682 markets).
- **Polymarket CLOB price history** (<https://clob.polymarket.com/prices-history>) gives the home team's price, which is the market's implied win probability, every minute from one hour before tip-off to four hours after. When minute history is too sparse, the code rebuilds prices from <https://data-api.polymarket.com/trades>; only one game needed this.
- **NBA games and play-by-play** come from the `nba_api` package (<https://github.com/swar/nba_api>). `LeagueGameFinder` gives the 1,525 games with their dates, teams, and results, and the live play-by-play gives `period`, `clock`, `timeActual` (the real-world time of each play), `scoreHome`, `scoreAway`, and `teamTricode`.

The planned scope was the 2025-26 season plus 2026-27 through November 17, 2026. In practice, the NBA's content delivery network blocked my computer after about 600 play-by-play downloads and never lifted the block before the deadline. The final analysis therefore uses the **607 games** played from October 21, 2025 to January 16, 2026, all from the regular season. Section 8 discusses what this means for the results.

# 5. Method

My work follows the pipeline in Figure 1, which I drew in Figma before writing any code. `fetch_data.py` downloads and caches the raw data, `data_processing.py` holds the pure cleaning and joining functions, `eda.py` builds the analysis tables and the exploratory figures, and `analysis.py` answers the four questions.

![Data flow from the raw APIs to Questions 1–4 (drawn in Figma).](figures/fig0_dataflow.png){width=100%}

**Building the table.** I parse the team tokens from the nested JSON and match each market to its NBA game when both teams and the date agree. I try the exact date first, because teams sometimes play back-to-back nights, and I log every failure instead of fixing it by hand. For each game I build a one-minute grid on real-world time and use `merge_asof` to attach the latest score and the price for that minute. The result is one row per game-minute with the price, score margin, period, and seconds remaining.

**Benchmark model.** The "fair" win probability comes from a logistic regression fit on a fixed 80% of games (chosen by a hash of the game ID). It predicts a home win from the margin, the margin divided by $\sqrt{\text{seconds left}+1}$, and the pregame log-odds of the Polymarket price at tip-off. The scaled margin captures the idea that a 5-point lead means far more with one minute left than with forty. The remaining 20% of games are held out to check its accuracy.

**Runs and reactions.** A run is 8 or more unanswered points within 180 game-seconds; overlapping windows in one streak count once. For each run, the *market reaction* is the change in the price's log-odds from 1 minute before the run starts to 2 minutes after it ends, signed so that positive means toward the running team. The *fair reaction* is the model's change over the same window. I work in log-odds because a 10-point move means much more at a price of 90% than at 50%.

**Question 1.** I regress the market reaction on the fair reaction with standard errors clustered by game, because runs in the same game are not independent (Cameron and Miller, 2015). The slope is the reaction coefficient $\beta$, and I test $H_0: \beta = 1$. Because my benchmark is estimated, its errors bias an ordinary slope toward zero. I therefore also report an instrumental-variable (IV) slope that uses run size divided by $\sqrt{\text{seconds left}+1}$ as the instrument, plus a fit with the most extreme 1% of reactions trimmed.

**Question 2.** The *drift* is the market's change from 2 to 10 minutes after the run ends minus the model's change. As a placebo, I compute the same drift at three random minutes per game that are at least 15 minutes from any run, with a random sign. I compare the two means with a bootstrap that resamples whole games 2,000 times.

**Question 3.** I add interactions between the fair reaction and the quarter, whether the pregame underdog is on the run, and the market's volume tercile. A joint Wald test checks whether all six interactions are zero, and I also fit the slope within each group.

**Question 4.** I simulate buying the team that got run on 2 minutes after the run and selling 10 minutes later. Buying costs half the spread and selling loses half, so the net return is $(p_{\text{exit}} - s/2)/(p_{\text{entry}} + s/2) - 1$. I keep entry prices between 0.05 and 0.95, because near 0 a one-cent move is a huge percentage, and I test $H_0$: mean return $\le 0$ with a one-sided game bootstrap at spreads of 0, 1, and 2 cents.

# 6. EDA

My exploratory analysis had two jobs: find the problems in the data before they could change a result, and check that each assumption behind my tests was reasonable.

**The data was messier than the documentation suggested.** First, 167 of 1,682 markets did not match a game: 154 were preseason games, 6 were duplicate markets for one game (I keep the most traded), 5 were ambiguous, and 2 used "PHO" for Phoenix instead of a team name. Second, the NBA feed logs some plays late, carrying an old score. When I first sorted plays by the order they were logged, my code found impossible "40-0 runs." I fixed this by sorting plays by game time and never letting a score go down. Third, Polymarket's minute prices arrive about 6 seconds after each minute. My first alignment paired each score with a price almost a minute old, which created a fake one-minute "lag" in the market. Assigning each price to the minute it falls in removed it. Without these three checks, Question 1 and Question 2 would both have had the wrong answer.

**The markets are deep and the prices are fresh.** Figure 2 shows that most games trade \$1 to \$3 million (median \$1.9 million), so even my "low volume" tercile is a liquid market. Within games, 98.4% of minutes have a price no older than three minutes, and the price moves in 73% of minutes. This matters because a stale price would look like underreaction.

![Market volume on a log scale with tercile cut-offs (a) and markets per month (b).](figures/fig1_markets.png){width=90%}

**Price changes have very fat tails.** The minute-to-minute change in log-odds has a kurtosis of 122, compared with 3 for a normal distribution (Figure 3b). A few minutes, such as a buzzer-beater, move the price enormously while most minutes barely move it. This is why I use clustered errors and a bootstrap instead of ordinary $t$-tests. Figure 3a follows Dallas against San Antonio on October 22, 2025. The Spurs' 13-0 second-quarter run cut Dallas from about 63% to 35%, and the market and model fell together.

![One game's price and benchmark, with Spurs runs shaded (a), and minute log-odds changes against a normal curve (b).](figures/fig2_prices.png){width=90%}

**Runs are common and evenly spread.** The 607 games have 2,202 runs (3.6 per game). Figure 4 shows that runs are about equally common in every quarter, so the quarter comparison in Question 3 is balanced. Favorites and underdogs are on 1,206 and 996 runs, and every group has at least 440 runs except overtime (10), which I merged into the fourth quarter.

![Runs per game by quarter (a) and the score margin at the end of each quarter (b).](figures/fig3_pbp.png){width=90%}

**The benchmark is a fair yardstick.** On the 116 held-out games, the model's Brier score is 0.152 and the market's is 0.149, and both are well calibrated (Figure 5). The market is slightly more accurate, which makes sense because it sees injuries, fouls, and lineups that my model does not. This is the measurement error that motivates the IV estimate in Question 1.

![The market's win probability by score margin and quarter (a) and the reliability of both forecasts on held-out games (b).](figures/fig5_minutes.png){width=90%}

The full seven-number summaries and categorical counts are in the Appendix.

# 7. Results

## Question 1: Bettors do not overreact to runs

The market's reaction to runs is very close to the model's. The average market reaction is 0.866 log-odds and the average model reaction is 0.858, so on average the price moves exactly as much as the game state justifies. For a team at 50%, a 0.86 log-odds move is a jump to about 70%.

Figure 6a plots every run, with the $y = x$ line that a rational market would follow. The points cluster tightly around that line, and Table 1 gives the formal tests.

{{table_q1}}
Table: Reaction coefficient $\beta$ (market reaction on model reaction), standard errors clustered by game.

The ordinary slope is 0.88, and it is significantly below 1. Taken at face value, that would mean *underreaction*: when the model says a run should move the price a lot, the market moves only 88% as much. However, I do not think this is the right reading. The regression also has a positive intercept (0.11), so the market moves a little *more* than the model on small runs and a little less on very large ones. That is the pattern errors in the benchmark produce. My model ignores injuries, fouls, and lineups, so its "fair" reaction is the true reaction plus noise, and noise in the explanatory variable always pulls a slope toward zero. The IV estimate is built to remove this bias, and it gives 0.94 with a 95% interval of 0.86 to 1.02, which includes 1 ($p = 0.13$). Its first stage is strong ($t = 9.4$), so the instrument is not weak.

![Market against model reaction for every run (a) and the average path of both around runs (b). Shaded bands are 95% CIs.](figures/fig6_validity.png){width=90%}

**This is the opposite of what I expected in my proposal.** I predicted that a loud, emotional event would make bettors overreact, as the hot-hand literature suggests. Instead, Polymarket prices a run almost exactly as a simple model does. One explanation is who sets the price. The final price is not the average fan but the marginal trader, and in a market with \$2 million of volume, many of those traders are likely using models of their own. A second explanation is that the hot-hand "fallacy" is itself weaker than once thought: Miller and Sanjurjo (2018) showed that the original studies were biased toward finding no hot hand, so a market that does not overreact may simply be right.

## Question 2: A small drift toward the runner, not reversion

If bettors overreacted, the price should drift back toward the model after a run. It does not. Figure 6b shows that the market and the model rise together during the run and then stay nearly flat. The average drift from +2 to +10 minutes is 0.025 log-odds after runs and $-0.006$ at placebo moments. The difference, 0.031 (95% CI 0.012 to 0.049, bootstrap $p < 0.001$), is positive: after a run, the market keeps moving very slightly *toward* the running team compared with the model.

Figure 8a shows how small this is. The drift distributions after runs and at placebo moments almost overlap, and only 52.7% of runs have a positive drift. At a price of 50%, 0.031 log-odds is less than one percentage point. Still, its direction matters. A continuation fits the slope below 1 from Question 1: the market takes in a little less than the full run at first and finishes the adjustment over the next few minutes. This is the "slow updating" that Hong and Stein (1999) describe in stocks, but here it is tiny and over in minutes.

## Question 3: Context matters little, except perhaps late in games

Figure 7 shows the reaction slope in each group, and Table 2 gives the numbers. Every slope is between 0.86 and 0.96, and the joint Wald test cannot reject that all six interactions are zero ($\chi^2 = 9.6$ with 6 degrees of freedom, $p = 0.14$).

![Reaction slope by quarter, runner role, and volume tercile, with clustered 95% CIs. The number of runs is in parentheses.](figures/fig7_context.png){width=95%}

{{table_q3}}
Table: Reaction slope and mean drift by group.

The clearest pattern is by quarter. The slope falls from 0.96 in the first quarter to 0.86 in the fourth, and the fourth-quarter interaction is significant on its own ($p = 0.013$). However, with six interactions tested, one result at that level is not strong evidence, and I would not call it a finding. If it is real, it may again come from the benchmark: late in close games my model moves very sharply, and that is exactly where measurement error in the "fair" reaction is largest. The runner's role and volume do not change the slope much. Runs by underdogs show more drift (0.057) than runs by favorites ($-0.001$), but that is a single comparison I did not plan in advance, so it is a lead for future work rather than a result.

## Question 4: Fading runs does not make money

The trading test follows directly from Questions 1 and 2. Because prices do not overreact, there is no reversion for a contrarian bettor to collect. Table 3 and Figure 8b show the result for 1,731 simulated trades.

{{table_q4}}
Table: Return from buying the team that got run on at +2 minutes and selling at +10 minutes.

Before any costs, the mean return is $+0.5\%$, with a 95% interval from $-1.5\%$ to $+2.8\%$, so there is no evidence it differs from zero ($p = 0.31$). Fewer than half of the trades (47.5%) win. Any realistic cost makes the strategy lose money: a 1-cent spread gives $-3.7\%$ per trade and a 2-cent spread gives $-7.6\%$. The cost hurts this much because the team that got run on is usually the cheaper side, and a cent is a large share of a 30-cent price.

![Drift after runs and at placebo minutes (a), and the mean net return from fading runs by spread with bootstrap 95% CIs (b).](figures/fig8_fade.png){width=90%}

**Taken together,** my four answers describe a market that is close to efficient for this kind of news. The price moves about as much as it should, finishes adjusting within minutes, and leaves no profit for someone betting against the crowd's emotion. That is a less exciting result than the one I proposed, but I think it is the more important one: the most visible behavioral story about sports bettors does not show up in the price.

# 8. Impact and Limitations

**Who could benefit.** Fans and journalists who quote live Polymarket odds can take these results as evidence that, at least after scoring runs, the odds are a reasonable real-time forecast. Researchers studying prediction markets get a clean test of a much-discussed behavioral bias, and my code can be reused for other events, such as timeouts or star players leaving the game. Market designers may also care that their prices absorb news quickly.

**Who could be harmed or excluded.** The main risk is that a result like Question 4 is read as betting advice. It is not. My simulation ignores fees, slippage, and the chance that a real order moves the price, and a strategy with a positive backtest can still lose money. Sports betting can be addictive, and research that seems to promise an edge can draw people into it; I state the negative result plainly for that reason. The data also excludes people. Polymarket's traders are not a random sample of fans: they are people with crypto wallets and access to a market that is restricted in some countries, so "the crowd" here is a narrow and probably more sophisticated group. My conclusions say nothing about how casual fans or traditional sportsbooks price runs.

**Biases and limitations in the data.** The biggest limitation is coverage. Because of the NBA download block, my 607 games are all from October 21, 2025 to January 16, 2026. They include no playoff games, where stakes and attention are highest and overreaction might be stronger, and no late-season games, where tanking teams could change behavior. The games I have are also the most liquid markets on Polymarket, so the results may not hold for thinly traded markets.

**Limitations of the method.**

- **The benchmark is simple.** It knows only the score, the time, and the pregame price. It does not know about fouls, injuries, or lineups, and Question 1 shows that this noise is enough to move the slope from about 0.94 to 0.88. A richer model, for example one with possession and team ratings, would give a sharper test.
- **One-minute resolution.** Prices are minute snapshots, so a reaction that happens within seconds and one that happens within a minute look the same. My windows (1 minute before to 2 minutes after) were chosen in advance and not tuned, but other windows could give somewhat different numbers.
- **No real bid-ask spread.** The price history is a last-trade or midpoint series, not the price a bettor could actually get. I show 1- and 2-cent spreads instead of measuring the spread, so Question 4 is an approximation.
- **The run definition is a choice.** "8-0 within 3 minutes" is common in broadcasting, but it is not the only reasonable definition, and smaller runs may be priced differently.
- **Multiple testing.** I report four main tests and a few group comparisons. Before writing this report, I also ran an exploratory search of many more patterns (`edge_search.py`), which I kept separate so it could not shape the main tests. Any pattern from that search, like the underdog drift above, should be confirmed on new games before anyone relies on it.

**How to use these conclusions.** They support the claim that Polymarket NBA prices do not overreact to scoring runs during the regular season. They should not be used to claim the market is efficient for every kind of news, to predict playoff behavior, or to make betting decisions.

# 9. Challenge Goals

**Messy Data** expanded beyond my proposal. I planned to handle pagination, rate limits, and nested JSON, and I did, but the hardest problems were ones the documentation never mentions: late-logged plays with stale scores, back-to-back games that break a simple date match, missing volume on 10% of markets, minute prices that arrive seconds after the minute, and a content delivery network that blocks fast clients. The last one changed my scope. My fetch now waits 1.5 seconds between games, stops after five straight failures, and resumes from the cache, so the remaining games can be added later without changing any code.

**Result Validity** stayed the same in scope and grew in depth. I built everything I proposed: clustered standard errors for $\beta$, a game bootstrap for the drift, a placebo test at random moments, and a calibration check of the benchmark on held-out games. I added two things the data showed I needed. The IV estimate deals with measurement error in the benchmark, which turned out to explain most of the gap between $\beta$ and 1. The spread bands deal with the missing bid-ask data in Question 4.

\needspace{16\baselineskip}

# 10. Work Plan Evaluation

My proposed plan had five tasks totaling 30 hours. Table 4 compares it with my estimate of the actual time.

| Task | Planned | Actual (est.) |
|---|---|---|
| 1. Setup and API exploration | 3 h | 3 h |
| 2. Polymarket pipeline | 8 h | 7 h |
| 3. NBA pipeline and join | 7 h | 11 h |
| 4. Benchmark model and run detection | 6 h | 7 h |
| (not in plan) Statistical tests for Questions 1–4 | 0 h | 6 h |
| 6. Visualization and report | 6 h | 9 h |
| **Total** | **30 h** | **43 h** |

Table: Planned and actual hours (actual hours are my estimates).

My estimates were close for the parts I understood before starting. Setup and the Polymarket pipeline went about as planned, because the Polymarket API behaved as documented once I found that `clobTokenIds` is a JSON string. The NBA pipeline took much longer, because the late-logged plays, back-to-back games, and the download block were problems I could only discover in the data. My plan also had a gap: I listed no task between run detection and the report, but the statistical tests for Questions 1–4 were a full task on their own. Finally, the report took longer than planned because the results came out opposite to my hypothesis, and explaining an unexpected result well took more care than confirming an expected one would have.

# 11. Testing

I tested my code because a quiet bug in parsing, matching, or run detection would change every number in this report without any error message. I used two assert-based test programs, both runnable with `python`.

**`test_eda.py`** (13 tests) checks the data pipeline on small fixtures in `tests/data/` whose correct answers I worked out by hand. For example, a fake game contains a 9-0 run, a 7-0 burst (too small), a slow 8-0 streak over 270 seconds (too slow), and a fourth-quarter 8-0 run, and run detection must return exactly the two real runs with the right sizes and margins. After the "40-0 run" bug, I added rows that were logged late with a stale score and must not create a run. Other tests check clock parsing (`PT11M32.00S` is 692 seconds, and overtime periods are 300 seconds), market matching (a back-to-back game, "PHO," a preseason game, and a duplicate market), and the price alignment (a price printed seconds after a minute belongs to that minute and is carried forward for at most three minutes). A final test runs the whole EDA pipeline on the committed 10-game sample and checks invariants: every price is between 0 and 1, every run has at least 8 points, and every game appears in the minute table.

**`test_analysis.py`** (8 tests) checks the statistics on fake data where the right answer is known. When the market reaction is built as exactly 1.0 times the model reaction plus noise, the clustered test must not reject $\beta = 1$; when it is built as 0.5 times, the test must reject and the interval must cover 0.5. The IV slope is checked against a three-row example computed by hand, the bootstrap must keep whole games together and give the same answer with the same seed, a known 0.2 shift in drift must be detected, and the net-return formula is checked by hand (buying at 0.40 and selling at 0.50 with a 2-cent spread returns $0.49/0.41 - 1$).

I also checked results by eye: prices should fall during the away team's runs, the event-study path should start at zero, and the reliability curve should follow the diagonal. Every module passes `flake8`. Together, these tests are why I trust the results: each step from raw JSON to a $p$-value is checked against an answer I know independently.

# 12. Citations and Collaboration

Claude (Anthropic's AI assistant) helped write and debug the code and draft this report; I checked its output against the data and tests. I also used Figma and the Polymarket (<https://docs.polymarket.com>), `nba_api`, pandas, matplotlib, seaborn, and statsmodels documentation.

- Cameron, A. C., and Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
- Croxson, K., and Reade, J. J. (2014). Information and efficiency: Goal arrival in soccer betting. *The Economic Journal*, 124(575), 62–91.
- De Bondt, W. F. M., and Thaler, R. (1985). Does the stock market overreact? *The Journal of Finance*, 40(3), 793–805.
- Gilovich, T., Vallone, R., and Tversky, A. (1985). The hot hand in basketball: On the misperception of random sequences. *Cognitive Psychology*, 17(3), 295–314.
- Hong, H., and Stein, J. C. (1999). A unified theory of underreaction, momentum trading, and overreaction in asset markets. *The Journal of Finance*, 54(6), 2143–2184.
- Miller, J. B., and Sanjurjo, A. (2018). Surprised by the hot hand fallacy? A truth in the law of small numbers. *Econometrica*, 86(6), 2019–2047.
- Wolfers, J., and Zitzewitz, E. (2004). Prediction markets. *Journal of Economic Perspectives*, 18(2), 107–126.

\newpage

# Appendix

## Seven-number summaries

{{table_quant}}
Table: Seven-number summaries of the main quantitative variables (letter = source table: A markets, B prices, C play-by-play, D games).

## Categorical counts

{{table_cats_all}}
