"""Synthetic examples only. Never add real credentials to these fixtures."""

# Each tuple is (expected category, surrounding text, value).
POSITIVES = [
    ("api_key", "X-API-Key: {}", "synthetic-key-001"),
    ("api_key", "SERVICE_API_KEY='{}'", "demo_key_00001"),
    ("api_key", "Key {}", "sk-" + "example" * 4),
    ("api_key", "{}", "AIza" + "x" * 35),
    ("api_key", "{}", "sk_test_" + "demo" * 5),
    ("access_token", "Authorization: Bearer {}.", "synthetic.demo.token"),
    ("access_token", "{}", "eyJdemo123.example000.synthetic"),
    ("access_token", "{}", "ghp_" + "demo" * 6),
    ("access_token", "{}", "xoxb-" + "demo" * 6),
    ("access_token", "clientSecret = {}", "synthetic-only-01"),
    ("access_token", "refresh_token: {}", "demo-token-0000"),
    ("access_token", "ACCESS_TOKEN=\"{}\"", "demo short"),
    ("password", "password: {}", "pretend!123"),
    ("password", "DB_PASSWORD='{}'", "two words!@#$"),
    ("password", "passwd={}", "👋notreal"),
    ("password", 'pwd="{}"', r'escaped\"quote'),
    ("password", "Password is {}", "Synthetic1!"),
    ("password", "pass\u200bword={}", "demo\u2060value"),
    ("otp", "OTP is {}.", "012345"),
    ("otp", "{} is your OTP.", "001 234"),
    ("otp", "OTP for login is {}", "234567"),
    ("otp", "Your verification code: {}", "1234"),
    ("otp", "One-time password = {}", "12345678"),
    ("pin", "PIN: {}", "0098"),
    ("pin", "Your PIN is {}.", "123456"),
    ("pin", "UPI_PIN={}", "0123"),
    ("cvv", "CVV: {}", "012"),
    ("cvv", "CVC2 = {}", "0000"),
    ("cvv", "CVV is {}", "123"),
    ("private_key", "Before {} after", "-----BEGIN PRIVATE KEY-----\ndemo\n-----END PRIVATE KEY-----"),
    ("private_key", "{}", "-----BEGIN RSA PRIVATE KEY-----\ntruncated"),
    ("private_key", "{}", "-----BEGIN OPENSSH PRIVATE KEY-----\ndemo\n-----END OPENSSH PRIVATE KEY-----"),
    ("private_key", 'PRIVATE_KEY="{}"', "dummy string"),
    ("connection_string", "Use {}.", "postgresql://demo:synthetic@db.invalid:5432/demo"),
    ("connection_string", "{}", "mongodb+srv://demo:synthetic@db.invalid/demo"),
    ("connection_string", "{}", "mysql://db.invalid/demo?password=demo"),
    ("connection_string", "{}", "rediss://:demo@db.invalid:6379/0"),
    ("connection_string", "{}", "Server=db.invalid;User Id=demo;Password=synthetic"),
    ("connection_string", "DATABASE_URL={}", "postgres://db.invalid/demo"),
]
CONTROLS = [
    "API key rotation", "API keys: documentation", "API_KEY=[REDACTED_API_KEY]",
    "Set API_KEY=<value>", "Example: demo-token-1234", "Reset your password.",
    "A password is required.", "The password is incorrect.", "Password policy: use 12 characters",
    "Bearer of good news", "token count: 123456", "The token expired", "OTP: expired",
    "Order 123456 arrived", "Invoice for 2026-12-16", "Use a 4-digit PIN.",
    "PIN code: 560001", "pin this message", "CVV: 12345", "OTP: 123456789",
    "Call support on extension 123", "Version: 1.2.3", "Account balance: 123456",
    "-----BEGIN PUBLIC KEY-----\ndemo\n-----END PUBLIC KEY-----",
    "postgresql://localhost/demo", "Server=localhost;Database=demo", "https://example.org",
]


if __name__ == "__main__":
    from collections import Counter
    from agent_output_guardrails import PIIScanner, SECRET_CATEGORIES

    scanner = PIIScanner(list(SECRET_CATEGORIES))
    totals, correct = Counter(), Counter()
    for category, template, value in POSITIVES:
        result = scanner.check(template.format(value))
        totals[category] += 1
        if result.transformed_output == template.format(f"[REDACTED_{category.upper()}]"):
            correct[category] += 1
    for category in totals:
        print(f"{category}: {correct[category]}/{totals[category]} exact")
    results = [scanner.check(text) for text in CONTROLS]
    print(f"Controls unchanged: {sum(r.passed and r.transformed_output is None for r in results)}/{len(results)}")
