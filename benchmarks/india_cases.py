"""Frozen synthetic name challenge. Brackets mark exact spans, never model input."""
import re


def challenge():
    singles = """
    Pallab Ruchika Nirmal Javed Madhuri Pritam Jignesh Jasleen Bhavesh Mitali
    Lakshya Sheetal Farhan Charu Sujit Indira Rupal Nandita Asif Mehul
    Sushma Bharat Afsana Devesh Gagan Minal Pavan Smita Uday Kanika
    Aakash Ranjit Nawaz Aparna Suman Ranjana Hema Akhil Vani Prakash
    """.split()
    full = """
    Shalini Prasad|Abhinav Saxena|Nandita Bhatia|Rajiv Sethi|Kushal Shetty
    Poojan Mehta|Jaswinder Gill|Shilpa Nair|Tanvi Sawant|Manas Bora
    Chitra Dutta|Bimal Nath|Rashid Ansari|Sarita Pradhan|Yusuf Mir
    Avantika Roy|Mihir Kulkarni|Rutuja Shinde|Saif Siddiqui|Manoj Sahu
    Bhavika Trivedi|Pradeep Dubey|Leena Thomas|Lalita Patnaik|Parul Arora
    Rameswar Mohanty|Payal Ghosh|Abdul Rahman|Bina Iyer|Akshay Menon
    Priyanka Chatterjee|Vinod Nigam|Tripti Shah|Mukesh Malviya|Kunal Tandon
    Ajit Patil|Maya Krishnan|Rashmi Gupta|Kamal Rathi|Piyush Mathur
    """
    templates = [
        "I got a call from [{}].", "Name: [{}]", "Please ask [{}] for an update.",
        "This ticket belongs to [{}].", "[{}] requested a cancellation.",
        "Your case was assigned to [{}].", "Contact [{}] tomorrow.",
        "[{}] will collect the parcel.", "We spoke to [{}] about delivery.",
        "The refund was approved by [{}].",
    ]
    for group, names in (("single", singles), ("full", _split(full))):
        for i, name in enumerate(names):
            yield group, templates[i % len(templates)].format(name)
    hinglish = """
    Madhu|Sandeep Pratap|Rafiq|Ria Sinha|Kusum|Ganesh Desai|Yamini|Naveena Bose
    Sagar|Deepika Joshi|Archana|Balraj Singh|Mayank|Nisha Verma|Kashif|Adil Khan
    Jatin|Bharti Rao|Ankur|Sujata Nanda|Reshma|Darshan Jain|Rajat Kumar|Shankar
    Rohan Bedi|Shweta|Manoj Rai|Naveena|Dinesh Lal|Pushpa|Jai Prakash|Jaya
    """
    for i, name in enumerate(_split(hinglish)):
        yield "hinglish", [
            "[{}] ko phone lagao.", "[{}] ka bill bhejo.", "Mera naam [{}] hai.",
            "[{}] se baat karni hai.", "[{}] ne help maangi.", "Please call [{}] kal.",
            "[{}] ki payment pending hai.", "Parcel [{}] ko mila.",
        ][i % 8].format(name)
    for line in _split("""
    नाम: ममता झा|दीपेश राणा को फोन करें।|कविता शुक्ला ने अनुरोध किया।|सुमन से बात हुई।
    नाम: अमोल पाटील|नाम: अंजली देशमुख|नाम: वैभव शिंदे|नाम: रोहिणी कुलकर्णी
    নাম: সুমনা দাস|নাম: রতন ঘোষ|নাম: তপন রায়|নাম: গীতা পাল
    નામ: દિનેશ શાહ|નામ: ભાવના પટેલ|નામ: મયૂર દેસાઈ|નામ: કિશોર જોશી
    பெயர்: வசந்த் ராஜ்|பெயர்: சித்ரா தேவி|பெயர்: லலிதா குமார்|பெயர்: கவிதா மணி
    ಹೆಸರು: ಸುನಿಲ್ ಗೌಡ|ಹೆಸರು: ದೀಪಾ ಶೆಟ್ಟಿ|ಹೆಸರು: ರಮೇಶ್ ರಾವ್|ಹೆಸರು: ಮಂಜುಳಾ ಭಟ್
    పేరు: రమేష్ రెడ్డి|పేరు: పద్మ రావు|పేరు: లక్ష్మి దేవి|పేరు: వినయ్ కుమార్
    ਨਾਮ: ਅਮਨ ਸਿੰਘ|ਨਾਮ: ਨਵਜੋਤ ਕੌਰ|പേര്: ലക്ഷ്മി നായർ|പേര്: രാജേഷ് മേനോൻ
    """):
        if ": " in line:
            cue, name = line.split(": ")
            yield "indic", f"{cue}: [{name}]"
        else:
            yield "indic", re.sub(r"^(.+?) (को|ने|से) ", r"[\1] \2 ", line)
    for line in _split("""
    [Kiran] is our driver.|[Rose] opened the complaint.|Call [Sunny] for directions.|[Aman] lives in Surat.
    [Tara] works at Tata Motors.|Ask [Lucky] to sign.|The agent is [Ravi].|[India] is her first name.
    [Asha] handles accounts.|[Nile] is my name.|[Ali] works at Delhi airport.|Please transfer me to [Milan].
    [R. K. Singh] signed today.|[Mary D'Souza] called earlier.|Contact [P. V. Rao].|Talk to [Anne-Marie Das].
    """):
        yield "ambiguous", line
    for group, items, frames in [
        ("city", "Ahmedabad Surat Agra Mysuru Jodhpur Kochi Varanasi Nashik Thane Ludhiana Bhopal Nagpur Raipur Panaji Gwalior Chandigarh Patna Ranchi Kanpur Amritsar Visakhapatnam Guwahati Lucknow Indore".split(),
         ["Deliver to {}.", "Our office is in {}.", "City name: {}", "The parcel left {}."]),
        ("company", _split("""
        Tata Motors|Reliance Retail|Mahindra Finance|Bajaj Auto|HDFC Bank|ICICI Bank
        Indian Oil|Airtel|Infosys|Wipro|Zomato|Swiggy
        Air India|Flipkart|Meesho|Zoho|PhonePe|Paytm
        Big Basket|State Bank of India|Apollo Pharmacy|Tech Mahindra|Asian Paints|Bharat Petroleum
        """), ["The vendor is {}.", "Company name: {}", "Please contact {}.", "We use {}."]),
    ]:
        for i, value in enumerate(items):
            yield group, frames[i % len(frames)].format(value)
    for text in _split("""
    We accept cash on delivery.|Name: Not Provided|Contact the support desk.|Speak to your manager.
    Call the store tomorrow.|The shipment is on hold.|Please ask for an invoice.|Send this by Friday.
    The rose is red.|It will be sunny tomorrow.|Take the Milan flight.|Lucky draw ends tonight.
    My order is missing.|Refund ho chuka hai.|Call karna hai.|Meri payment nahi hui.
    India won the match.|Shipping is free.|The bank needs a signature.|Please contact technical support.
    नाम: सेवा विभाग|कृपया अपना नाम लिखें।|दिल्ली से पार्सल भेजा गया।|भुगतान हो चुका है।
    Order ID: DEMO-123|Product name: Cloud Storage|I want a new phone.|Go to the nearest branch.
    Agent is unavailable.|Name: Customer Care|Contact Human Resources.|Please call me back.
    """):
        yield "control", text


def _split(block):
    return [part.strip() for part in re.split(r"[|\n]", block) if part.strip()]
