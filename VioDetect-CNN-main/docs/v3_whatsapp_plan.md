# WhatsApp alerts via Twilio — sandbox plan (not built)

Status: **skipped** (decision 2026-12-06): Telegram is the mobile alert channel. Kept as a record. Telegram was tested for real on 2026-12-06: one alert with the peak snapshot was accepted by the Telegram API (`ok: true`) for the configured chat.

Original plan (2026-12-06), as asked. Facts are from Twilio's pages, read 2026-12-06:
- [sandbox docs](https://www.twilio.com/docs/whatsapp/sandbox) (modified 2026-08-19);
- [pricing](https://www.twilio.com/en-us/whatsapp/pricing) ("current as of September 2026");
- [self sign-up / production](https://www.twilio.com/docs/whatsapp/self-sign-up);
- [trials](https://www.twilio.com/docs/usage/trials).

## Steps

1. Create a Twilio account. A **trial** lasts 30 days, with free units of "WhatsApp messages: 100" and up to 5 verified recipients. The trial page does not say whether the sandbox works on a trial account; to be checked.
2. Turn on the **WhatsApp Sandbox**. It is only in the *legacy* Twilio Console ("The Sandbox isn't available in the Twilio Console").
3. Each recipient sends `join <your sandbox code>` from WhatsApp to the shared sandbox number **+1 415 523 8886**, or scans the QR code. **The session expires 3 days after joining**, so recipients must rejoin.
4. **Backend** (≈ half a day, same pattern as email and Telegram):
   - a `_send_whatsapp` in `notification_service.py` calling Twilio's Messages API with `from=whatsapp:+14155238886` and `to=whatsapp:+<number>`;
   - secrets in env vars `TWILIO_ACCOUNT_SID` and `TWILIO_AUTH_TOKEN`; recipient numbers in Settings;
   - the existing 60 s cooldown applies; tests use a fake sender, as in 7.5b.

## Limits that matter for alerts

- **Business-initiated messages:** from the sandbox, only Twilio's 3 pre-approved test templates are allowed (appointment reminder, order notification, verification code). **Custom templates are not allowed in the sandbox.**
- **The 24-hour window:** free-form text and media work only inside a 24-hour window, opened when the recipient messages the sandbox; sending `join` also opens it. **An alert at a random time will fail unless the recipient messaged the sandbox in the last 24 h.** So the sandbox suits a demo, not real alerting.
- **Snapshot image:** Twilio fetches media from a **public HTTPS URL**. The backend runs locally, so attaching the snapshot needs a tunnel (e.g. ngrok) or uploading the image somewhere public. Uploading would publish frames that may show people; not recommended. Text-only alerts work without this.
- **Rate:** the sandbox sends at most **1 message every 3 seconds**, and only to joined users.
- **Production:** Twilio says not to use the sandbox in production.

## Cost (per message)

- **Twilio:** $0.005 per WhatsApp message, inbound or outbound.
- **Meta:** charged per message.
  - Utility / authentication / service messages show $0.0034 in Twilio's calculator.
  - **Utility messages inside the 24-hour window are free.**
  - India-specific rates were not on the page as read.
- **Failed messages:** $0.001 each.
- **Sandbox:** messages are billed at standard pricing.
- **Example:** 100 alerts a month ≈ 100 × ($0.005 + up to $0.0034) ≈ **$0.50–0.85**, plus any number rental after the trial.

## Moving to production (if ever)

- A paid account, and your own number not already registered with WhatsApp.
- **Meta Business verification:** free, but "can take several weeks".
- A Meta-approved *utility* template for the alert text.

## Recommendation

- **Try the sandbox as a demo only**, text only, with recipients who message it daily.
- For dependable mobile alerts now, **Telegram** (already built) has no 24-hour window, template or public-URL constraints.
