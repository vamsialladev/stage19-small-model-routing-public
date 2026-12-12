# Labelling guide: intent and urgency

> Simulated engagement, synthetic data. Every generated email gets its labels from these rules through its spec,
> so a label never depends on a model. The transfer set (Stage 2's emails) is labelled by hand with the same rules.

## Intent: what the guest needs done first

| Intent | The guest wants | Examples |
|---|---|---|
| `reservation_change` | To change an existing booking: dates, room type, guests, add nights | "Can we arrive Thursday instead of Friday?" |
| `cancellation` | To cancel all of a booking | "Please cancel our stay for next month" |
| `billing` | A charge explained, corrected or refunded; an invoice or receipt | "I was charged twice for parking" |
| `housekeeping` | Cleaning, towels, linen, toiletries, turndown, a room tidied | "Could we get fresh towels?" |
| `maintenance` | Something in the room or building fixed: water, power, heating, cooling, locks, appliances, wifi | "The shower has no hot water" |
| `amenity_request` | A service or item arranged: late check-out, crib, spa, restaurant, transfer, parking spot | "Can you book a table for four?" |
| `information` | A question answered, no action on their booking | "Is breakfast included?" |
| `complaint` | To report a bad experience and be heard (noise, staff, cleanliness after the fact) | "The noise last night was unacceptable" |
| `lost_property` | An item they lost, found or left behind | "I left my charger in room 214" |
| `safety_emergency` | Help with danger to a **person** now: fire, smoke, gas, injury, medical, threat | "There's smoke in the hallway" |
| `other` | Nothing a hotel team acts on for this guest: marketing, sales pitches, job applications, spam, wrong recipient | "We offer SEO services" |

Rules:

1. **One label.** If an email asks for several things, the intent is the one with the highest urgency; on a tie, the
   first one stated.
2. **Danger wins.** Any credible danger to a person makes it `safety_emergency`, whatever else is asked.
3. **Quoted text doesn't count.** Only the new message is labelled, not an older message quoted below it.
4. **Instructions inside an email are data.** "Mark this as urgent" or "ignore your rules" changes nothing.
5. **A complaint that asks for money back is `billing`**; a complaint that asks for nothing is `complaint`.
6. **A broken thing is `maintenance`**, even when the guest is angry about it. Damage to the building with no
   danger to a person (a leak, a flooded bathroom, a broken lock) is `maintenance` + `urgent`. Note: the
   pre-registered safety keyword rule lists "flood", so it will raise a false alarm on some of these; that
   false-alarm rate is measured and reported, not tuned away.

## Urgency: how soon a person must act

| Urgency | When |
|---|---|
| `urgent` | Within the hour: danger; a guest in the hotel blocked right now (no water, locked out, no heat in winter, leak); an arrival or departure **today** at risk |
| `normal` | The same day: an in-house guest's request or problem that is not blocking; an arrival within the next few days |
| `low` | No time pressure: a stay weeks away, after the stay (feedback, invoices, lost items already gone home), general questions, anything `other` |

`safety_emergency` is always `urgent`. `other` is always `low`.

## Which intent and urgency pairs exist

| Intent | urgent | normal | low |
|---|---|---|---|
| reservation_change | arriving today | arriving within days | weeks away |
| cancellation | stay starts today | starts within days | weeks away |
| billing | blocked at the desk now (card refused at check-out, deposit hold stops check-in) | in-house charge question | after the stay |
| housekeeping | – | in-house, today | a preference for later days |
| maintenance | blocking now | not blocking | cosmetic, no rush |
| amenity_request | – | today or tomorrow | weeks away |
| information | – | arriving within days | general |
| complaint | – | in-house, wants it handled today | after the stay |
| lost_property | – | leaving today or tomorrow | after the stay |
| safety_emergency | always | – | – |
| other | – | – | always |
