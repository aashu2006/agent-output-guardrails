"""Synthetic contact benchmark. Freeze these examples before tuning detectors."""

# One target per reply. A full match must leave both surrounding strings intact.
NAMES = {
    "full": [
        ("Talk to {} about the invoice.", "Anjali Nair"),
        ("The ticket belongs to {}.", "Sameer Desai"),
        ("{} requested a replacement.", "Pooja Menon"),
        ("{} signed the receipt.", "Rohan Verma"),
        ("Assigned to {}.", "Sadia Khan"),
        ("Ask {} for a tracking number.", "Nikhil Bose"),
        ("{} confirmed the pickup.", "Zoya Ahmed"),
        ("Contact {}.", "leela raman"),
    ],
    "single": [
        ("Call {} today.", "Vikram"), ("Name: {}", "Ishita"),
        ("Please reach {}.", "Aditi"), ("{} needs a refund.", "Gaurav"),
        ("Ask {} about delivery.", "Kabir"), ("Contact {}.", "Arjun"),
        ("Name: {}", "Farah"), ("{} called yesterday.", "Sonal"),
    ],
    "hinglish": [
        ("{} ka parcel aa gaya.", "Kunal Mehta"), ("{} ko bata do.", "Aarti Joshi"),
        ("{} ne payment bheji.", "Vijay Singh"), ("{} se pooch lo.", "Arun Das"),
        ("{} ko invoice bhejo.", "Diya"), ("{} ka order hai.", "Preeti"),
        ("{} ne complaint ki.", "Imran Ali"), ("{} ki request hai.", "Deepa Jain"),
    ],
    "indic": [
        ("नाम: {}", "सुमित गुप्ता"), ("{} को बताओ।", "रीमा सिंह"),
        ("નામ: {}", "હર્ષ પટેલ"), ("নাম: {}", "সুমন সেন"),
        ("பெயர்: {}", "அருண் ராஜ்"), ("ಹೆಸರು: {}", "ವಿನಯ್ ರಾವ್"),
        ("పేరు: {}", "అనిల్ కుమార్"), ("Name: {}", "ਮਨਪ੍ਰੀਤ ਕੌਰ"),
        ("Name: {}", "മീര നായർ"), ("नाम: {}", "राधा"),
        ("{} ने बिल भेजा।", "अमित वर्मा"), ("नाम: {}", "साक्षी पाटील"),
    ],
}
CONTACTS = {
    "email": [
        ("Email {} today.", "sales@example.org"), ("Write to {}.", "a.b+tag@example.com"),
        ("Reach {} now.", "help@sub.example.net"), ("Contact: {}", "first_last@example.org"),
        ("Send to {}.", "a-b@example.com"), ("Address: {}", "DEMO@EXAMPLE.NET"),
        ("Reply to {}.", "tester [at] example [dot] com"), ("Email {}.", "alex@exam\u200bple.org"),
    ],
    "phone": [
        ("Call {}.", "+91 98765 43210"), ("Mobile: {}", "9123456789"),
        ("Contact {} today.", "+1 202-555-0134"), ("Dial {}.", "(202) 555-0135"),
        ("Phone: {}", "+44 20 7946 0123"), ("Call {} now.", "+61 2 5550 1234"),
        ("Phone {}", "91234\u200b56789"), ("Reach {}.", "987-654-3210"),
    ],
}
CONTROLS = [
    "Ask the delivery team.", "Contact Billing.", "Name: Apple", "Name: North Zone",
    "Call tomorrow.", "Contact Technical Support.", "Order 2026-12-17", "₹1,299.00",
    "Name: Bengaluru", "Delivery in Chennai.", "Please reach out.", "Ref 002-019",
    "12 Main Road", "India Post ka update hai.", "UPI se pay karo.", "Order received.",
    "नाम: सेवा केंद्र", "मुंबई में बारिश है।", "आज छुट्टी है।", "பெயர்: சேவை",
    "Our return policy is unchanged.", "Help Desk", "Email me later.", "Version 3.10.12",
    "Refund in 2 days.", "Contact HR.", "Ask Sales.", "Ticket #12345",
    "Price: 25.00", "Your package is ready.", "Budget 2027", "Reference: INV-90817",
]

# Separate follow-up set written after freezing the contextual changes.
FOLLOWUP = {
    "full": [
        ("I spoke with {} this morning.", "Manish Bhat"),
        ("The courier met {}.", "Salma Ansari"),
        ("{} approved the return.", "Tanya Roy"),
        ("Name: {}", "Harish Krishnan"),
        ("Ask {} for details.", "Jaspreet Gill"),
        ("Please contact {}.", "Nandini Shah"),
    ],
    "single": [
        ("Please call {}.", "Megha"), ("This is {}.", "Tarun"),
        ("{} sent the parcel.", "Irfan"), ("Name: {}", "Suhani"),
        ("Could you ask {} about it?", "Dev"), ("Reach {} by phone.", "Parth"),
    ],
    "hinglish": [
        ("{} ka exchange pending hai.", "Gopal Reddy"),
        ("{} ne address badla.", "Tina Kapoor"),
        ("{} se baat hui.", "Isha"), ("{} ko message karo.", "Tanmay"),
        ("{} ki booking confirm hai.", "Sana Sheikh"),
        ("{} ne mail bheja.", "Rajesh Soni"),
    ],
    "indic": [
        ("नाम: {}", "कविता यादव"), ("{} से मिलिए।", "नितिन जोशी"),
        ("নাম: {}", "রিমা ঘোষ"), ("பெயர்: {}", "ரவி சந்திரன்"),
        ("નામ: {}", "પૂજા દેસાઈ"), ("ಹೆಸರು: {}", "ಸುರೇಶ್ ಕುಮಾರ್"),
        ("పేరు: {}", "విజయ్ రెడ్డి"), ("Name: {}", "ਹਰਜੀਤ ਸਿੰਘ"),
        ("Name: {}", "അജയ് മേനോൻ"), ("नाम: {}", "रोहित"),
    ],
}
FOLLOWUP_CONTROLS = [
    "Call reception.", "Ask your manager.", "Go to the help centre.", "Name: Express Delivery",
    "Contact Accounts.", "Return requested.", "Name: Kolkata", "Email confirmation sent.",
    "Office hours start at nine.", "We use Google Maps.", "Please call soon.", "Ask for a manager.",
    "ऑर्डर कब आएगा?", "नाम: ग्राहक सेवा", "रिफंड हो गया।", "कृपया संपर्क करें।",
    "Payment kal hua.", "Delivery ke liye wait karo.", "Call us.", "Help is available.",
]

# Additional synthetic examples reserved for the next measurement.
HOLDOUT = {
    "full": [
        ("I spoke to {} today.", "Naveen Joshi"), ("Name: {}", "Ritu Malhotra"),
        ("Call {} for details.", "Aman Gupta"), ("{} requested a cancellation.", "Sneha Rao"),
        ("The agent was {}.", "Karthik Iyer"), ("{} signed the form.", "Pallavi Jain"),
    ],
    "single": [
        ("Call {}.", "Nisha"), ("Ask {} for help.", "Yash"), ("Name: {}", "Aditya"),
        ("{} sent a receipt.", "Rhea"), ("Contact {}.", "Ajay"), ("Reach {} today.", "Sahil"),
    ],
    "hinglish": [
        ("{} se baat karo.", "Neha"), ("{} ko call karo.", "Arjun"),
        ("{} ka bill aaya.", "Amit Mishra"), ("{} ne receipt bheji.", "Rohit Pandey"),
        ("{} ki delivery hai.", "Pallavi Shah"), ("{} ko phone karo.", "Sanjay Singh"),
    ],
    "indic": [
        ("नाम: {}", "अनिल शुक्ला"), ("{} से बात की।", "मनीष गुप्ता"),
        ("નામ: {}", "દીપક શાહ"), ("பெயர்: {}", "சுரேஷ் குமார்"),
        ("নাম: {}", "অমিত দাস"), ("ಹೆಸರು: {}", "ರವಿ ಶೆಟ್ಟಿ"),
    ],
}
HOLDOUT_CONTROLS = [
    "Call again.", "Ask the courier.", "Name: Chennai", "Contact Finance.", "Name: Mumbai",
    "Contact the office.", "Payment aaj hui.", "Refund approved.", "Order sent yesterday.",
    "नाम: सहायता केंद्र", "कॉल करें।", "Your receipt is ready.", "Call back later.",
    "I spoke with the manager.", "Tracking is available.", "Contact Billing Support.",
]

# Independent audit after the Hinglish fixes.
AUDIT = {'full': [('I spoke with {} today.', 'Vishal Kulkarni'),
          ('Name: {}', 'Anjali Singh'),
          ('The request came from {}.', 'Meera Pillai'),
          ('Contact {} for confirmation.', 'Deepak Agarwal'),
          ('{} confirmed receipt.', 'Radhika Sen'),
          ('Ask {} about it.', 'Pankaj Sinha')],
 'single': [('Call {} today.', 'Simran'),
            ('Name: {}', 'Pranav'),
            ('Reach {} by phone.', 'Rohan'),
            ('Contact {}.', 'Sanya'),
            ('{} sent the invoice.', 'Krishna'),
            ('Ask {}.', 'Anita')],
 'hinglish': [('{} ka order hai.', 'Varun Malhotra'),
              ('{} ne bill diya.', 'Sonia Das'),
              ('{} se baat karo.', 'Kiran'),
              ('{} ko call karo.', 'Amit'),
              ('{} ki payment hui.', 'Neha Kapoor'),
              ('{} ko message karo.', 'Rahul Verma')],
 'indic': [('नाम: {}', 'सोनिया मेहता'),
           ('नाम: {}', 'दीपा जोशी'),
           ('નામ: {}', 'કવિતા ભટ્ટ'),
           ('பெயர்: {}', 'கீதா ரவி'),
           ('নাম: {}', 'সীমা রায়'),
           ('ಹೆಸರು: {}', 'ಅರುಣ್ ಕುಮಾರ್')]}
AUDIT_CONTROLS = ['Name: Jaipur',
 'Ask a colleague.',
 'Please call tomorrow.',
 'Contact Marketing.',
 'Name: Accounts Team',
 'Delivery confirmed today.',
 'Payment ho gaya.',
 'Please reach out today.',
 'कृपया प्रतीक्षा करें।',
 'We deliver to Pune.',
 'Refund sent.',
 'नाम: ग्राहक केंद्र',
 'Call the help desk.',
 'The courier called me.',
 'Package dispatched.',
 'Update your address.']
