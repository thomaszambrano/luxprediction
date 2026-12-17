# 0003. Publish the code, never the data

Date: 2026-12-17

## Status

Accepted.

## Context

ADR 0001 made the repository public only once "data-source terms have been
reviewed". This is that review.

The statistics come from stats.nba.com through `nba_api`, which is itself MIT
licensed. The client's license covers the client; it says nothing about the
data the client fetches. That is governed by the
[NBA.com Terms of Use](https://www.nba.com/termsofuse).

What those terms say, as read on 2026-12-17:

- Basketball Content, which the terms define to include statistics and scores,
  may not be reproduced, republished or distributed without written permission
  (section 1). Downloads are permitted "for your personal, noncommercial use".
- NBA Statistics may be used for legitimate news reporting or private,
  non-commercial purposes, with prominent attribution to NBA.com (section 9).
- They may not be used in connection with gambling, including legal gambling,
  nor in fantasy games, nor in commercial products or services.
- They may not be used in a product that features a database of comprehensive,
  regularly updated statistics without express prior consent.

Two things the terms do **not** appear to say, having read sections 1-8
verbatim: there is no explicit prohibition on automated access, scraping or
crawling, and nothing addresses publishing source code that calls the
endpoints. `nba_api` is itself public and widely used.

This is a reading of a licence by a developer, not legal advice.

## Decision

Publish the code under MIT. Never commit the data.

- `data/` stays in `.gitignore`, so a clone gets the code that fetches the
  statistics, not the statistics. This keeps the project clear of the
  redistribution clause, which is the clause that actually bites.
- The README attributes the data to NBA.com, as section 9 requires.
- The project stays non-commercial, and the README says plainly that it is not
  a betting tool.
- Model artefacts are also ignored, so no fitted parameters derived from the
  data are distributed either. Only the model card, which holds scores and
  feature names, is versioned.

## Consequences

A fresh clone cannot reproduce the results without first running the ingest
step, which takes a few minutes and hits NBA.com. That is the cost of not
redistributing, and it is the right trade.

The database clause is the one to watch. It constrains a product that
*presents* comprehensive, regularly updated statistics. A local tool that
fetches data to make a forecast is a long way from that. A hosted service with
a continuously refreshed public stats page would not be, and would need express
prior consent. Serving this model publicly is therefore not a packaging
decision; it is a question to settle with the NBA first.
