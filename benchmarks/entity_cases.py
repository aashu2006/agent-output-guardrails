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
