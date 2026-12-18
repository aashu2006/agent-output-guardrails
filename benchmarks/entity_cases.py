"""Synthetic contrast set. These values are fixtures, never detection rules."""


def challenge():
    first = "Deepali Parag Zeenat Arjun Shirish Manisha Amrita Bharat Akash Madhav Nupur Dhanush Navya Hriday Durga Raghav Nilesh Parveen Jaya Tejas Charan Aarti Vinita Rohan Nikhil Bhavna Preeti Rajeev Snehal Anwar Anisha Pranav Jatin Divya Zoya Harish Aman Kalyani Aakash Seema".split()
    last = "Desai Reddy Khanna Ali Bhatia Shetty Dutta Mirza Babu Sharma Shah Roy Verma Patil Basu Kulkarni Gupta Rao Mehta Das".split()
    brands = "Lotus Sunrise Star Heritage Pearl Orchid Bharat Kaveri Krishna Maruti Ashoka Jaya Vikas Aman Vishal Asha Shakti Kamal Deepak Anand".split()
    sectors = "Logistics Textiles Insurance Foods Technologies Bank Capital Electronics Motors Travels Industries Software".split()
    cities = "Udaipur Dehradun Jabalpur Kottayam Madurai Bhuj Meerut Srinagar Kolhapur Shimla Rajkot Kozhikode Durgapur Puducherry Siliguri Noida Vadodara Ajmer Kota Shillong".split()
    for i, name in enumerate(first):
        for j, frame in enumerate([
            "Please call {} about the replacement.", "The account holder is {}.",
            "The caller introduced herself as {}.", "Kal {} se baat hui thi.",
            "{} raised a ticket yesterday.", "Customer name: {}",
            "{} works for " + brands[i % 20] + " " + sectors[i % 12] + ".",
        ]):
            person = name if j in (2, 4) else name + " " + last[(i + j * 3) % 20]
            yield "mixed" if j == 6 else "person", frame.format("[" + person + "]")
    for i, brand in enumerate(brands):
        for j, frame in enumerate([
            "Company name: {}", "The company is {}.", "Employer: {}", "We partnered with {}.",
            "The supplier is {}.", "Please contact {} for a quote.", "{} Pvt Ltd sent an invoice.",
            "Our order shipped via {}.", "Organisation: {}", "Merchant name: {}",
        ]):
            company = brand if j in (1, 8) else brand + " " + sectors[(i + j) % 12]
            yield "company", frame.format(company)
    for city in cities:
        for frame in ["The parcel reached {}.", "Dispatch city: {}", "The new office is in {}.", "Ship to {} tomorrow."]:
            yield "city", frame.format(city)


def holdout():
    """Additional templates for business contexts and people with similar names."""
    for word in "Surya Aditi Gauri Naina Samir Ajay Parth Keshav Veena Diya".split():
        for template in (
            "Please contact [{}] at the bank.", "Please contact [{} Jain] for a quote.",
            "Company contact: [{} Kapoor]", "I spoke with [{}] from the insurance team.",
            "Our supplier is [{} Nair].", "[{}] is the owner of a logistics company.",
            "The customer [{} Kumar] requested an exchange.", "Ask [{}] to call the vendor.",
        ):
            yield "person", template.format(word)
        for template in (
            "Registered company: {} Enterprises", "We ordered from {} Pharmaceuticals.",
            "Our vendor is {} Services.", "{} Limited submitted a bid.",
            "We buy from {} Trading.", "We use {} for payroll.",
        ):
            yield "company", template.format(word)


def support():
    """Frozen support scenarios. Names are synthetic fixtures, never model hints."""
    people = (
        "Zubin Contractor", "Meher Vakharia", "Tashi Namgyal", "Rinchen Dolma",
        "Lalrinpuii Sailo", "Imran Kazi", "Bina Kharshiing", "Firoz Padamsee",
        "Mitali Apte", "Hemant Kamat", "Anagha Lele", "Jasleen Bedi",
        "Ritwik Chatterjee", "Anirudh Gokhale", "Shalini Menon", "Harleen Gill",
        "Roshni Kurian", "Pradyut Bora", "Kavya Krishnan", "Sameera Lobo",
        "Roshan Dsouza", "Rehana Siddiqui", "Dhiren Vora", "Shreya Nambiar",
        "Debojit Saikia", "Vineeth Pillai", "Irfan Qureshi", "Zoya Merchant",
        "Lobsang Tsering", "Sharvari Gupte",
    )
    frames = (
        "{} paid ₹730 at the kiosk.", "Please reissue the pass to {}.",
        "Company representative: {}", "{} ko tracking link bhej do.",
        "I refunded {} yesterday.",
    )
    for person in people:
        for i, frame in enumerate(frames):
            yield "person", frame.format("[" + (person.split()[0] if i == 4 else person) + "]")
    for brand in "Nirmal Komal Sahil Milan Kiran Sandhya Ruchi Anmol Prem Jyoti Chandan Neel Tarun Nidhi Dev".split():
        for frame in ("Legal entity: {} Pvt Ltd", "The courier company is {} Logistics.",
                      "Registered business name: {} Technologies", "We subscribed to {}.",
                      "Payment processor: {} Finance"):
            yield "company", frame.format(brand)
    for city in "Hampi Gangtok Alwar Kollam Nashik Munnar Panaji Rourkela Mangaluru Aizawl Patiala Thane Guntur Vellore Itanagar".split():
        yield "city", f"Warehouse location: {city}."


def payment_holdout():
    """Additional minimal pairs for people, merchants and ambiguous payment subjects."""
    people = (
        "Amrita Hazarika", "Dhruv Shah", "Kanishka Pillai", "Deepika Hegde",
        "Varsha Bhandari", "Hiren Thakkar", "Neeraj Negi", "Urvashi Rawat",
        "Ayesha Sheikh", "Akhil Joshi", "Bhargav Naik", "Nandini Sundar",
        "Vikrant Sawant", "Sonal Puri", "Nitin Ghosh", "Madhuri Rane",
        "Pallavi Dey", "Hardik Bhatt", "Tanmay Kulkarni", "Salma Ansari",
    )
    for person in people:
        first = person.split()[0]
        yield "person", f"[{person}] paid ₹140 for delivery."
        yield "person", f"Payment processor contact: [{person}]"
        yield "person", f"[{person}] from {first} Retail Ltd raised a dispute."
        yield "company", f"{first} Retail paid ₹140 for delivery."
        yield "company", f"Payment processor: {first} Capital"
        yield "company", f"{first} Foods Private Limited settled the balance."
