import pandas as pd
import random


df = pd.read_csv("data/final_data.csv")


df['State Name'] = df['State Name'].str.strip()


state_cities = {
    "Jammu and Kashmir": ["Srinagar", "Jammu", "Anantnag", "Baramulla"],
    "Uttar Pradesh": ["Lucknow", "Kanpur", "Varanasi", "Agra", "Meerut", "Ghaziabad", "Prayagraj"],
    "Maharashtra": ["Mumbai", "Pune", "Nagpur", "Nashik", "Aurangabad", "Thane", "Kolhapur"],
    "Karnataka": ["Bangalore", "Mysore", "Hubli", "Mangalore", "Belgaum", "Dharwad"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai", "Salem", "Tiruchirappalli", "Erode"],
    "West Bengal": ["Kolkata", "Howrah", "Asansol", "Siliguri", "Durgapur", "Malda"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Kota", "Bikaner", "Ajmer", "Udaipur"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Bhavnagar", "Jamnagar"],
    "Madhya Pradesh": ["Indore", "Bhopal", "Jabalpur", "Gwalior", "Ujjain", "Sagar"],
    "Bihar": ["Patna", "Gaya", "Bhagalpur", "Muzaffarpur", "Purnia"],
    "Andhra Pradesh": ["Visakhapatnam", "Vijayawada", "Guntur", "Nellore", "Kurnool", "Tirupati"],
    "Telangana": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar", "Khammam"],
    "Kerala": ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur", "Kollam"],
    "Odisha": ["Bhubaneswar", "Cuttack", "Rourkela", "Berhampur", "Sambalpur"],
    "Punjab": ["Ludhiana", "Amritsar", "Jalandhar", "Patiala", "Bathinda"],
    "Haryana": ["Faridabad", "Gurgaon", "Panipat", "Ambala", "Yamunanagar"],
    "Delhi": ["New Delhi", "Dwarka", "Rohini", "Najafgarh"],
    "Assam": ["Guwahati", "Silchar", "Dibrugarh", "Jorhat", "Nagaon"],
    "Chhattisgarh": ["Raipur", "Bhilai", "Bilaspur", "Korba"],
    "Jharkhand": ["Ranchi", "Jamshedpur", "Dhanbad", "Bokaro Steel City"],
    "Uttarakhand": ["Dehradun", "Haridwar", "Haldwani", "Roorkee"],
    "Himachal Pradesh": ["Shimla", "Solan", "Dharamsala", "Mandi"],
    "Goa": ["Panaji", "Margao", "Vasco da Gama"],
    "Tripura": ["Agartala"], "Meghalaya": ["Shillong"], "Manipur": ["Imphal"],
    "Nagaland": ["Kohima", "Dimapur"], "Arunachal Pradesh": ["Itanagar"],
    "Sikkim": ["Gangtok"], "Mizoram": ["Aizawl"], "Puducherry": ["Puducherry"],
    "Chandigarh": ["Chandigarh"]
}


city_coords = {
    "Srinagar": (34.0837, 74.7973), "Jammu": (32.7266, 74.8570), "Anantnag": (33.7311, 75.1487), "Baramulla": (34.2023, 74.3436),
    "Lucknow": (26.8467, 80.9462), "Kanpur": (26.4499, 80.3319), "Varanasi": (25.3176, 82.9739), "Agra": (27.1767, 78.0081),
    "Mumbai": (19.0760, 72.8777), "Pune": (18.5204, 73.8567), "Nagpur": (21.1458, 79.0882), "Nashik": (19.9975, 73.7898),
    "Bangalore": (12.9716, 77.5946), "Mysore": (12.2958, 76.6394), "Hubli": (15.3647, 75.1240), "Mangalore": (12.9141, 74.8560),
    "Chennai": (13.0827, 80.2707), "Coimbatore": (11.0168, 76.9558), "Madurai": (9.9252, 78.1198), "Salem": (11.6643, 78.1460),
    "Kolkata": (22.5726, 88.3639), "Howrah": (22.5958, 88.2636), "Asansol": (23.6739, 86.9524), "Siliguri": (26.7271, 88.3953),
    "Jaipur": (26.9124, 75.7873), "Jodhpur": (26.2389, 73.0243), "Kota": (25.2138, 75.8648), "Bikaner": (28.0229, 73.3119),
    "Ahmedabad": (23.0225, 72.5714), "Surat": (21.1702, 72.8311), "Vadodara": (22.3072, 73.1812), "Rajkot": (22.3039, 70.8022),
    "Indore": (22.7196, 75.8577), "Bhopal": (23.2599, 77.4126), "Jabalpur": (23.1815, 79.9864), "Gwalior": (26.2183, 78.1828),
    "Patna": (25.5941, 85.1376), "Gaya": (24.7914, 84.9994), "Bhagalpur": (25.2425, 86.9718), "Muzaffarpur": (26.1209, 85.3647),
    
}



def assign_city(row):
    state = row['State Name']
    if row['City Name'] == "Unknown" or row['City Name'] not in city_coords:
        if state in state_cities:
            return random.choice(state_cities[state])
    return row['City Name']

df['City Name'] = df.apply(assign_city, axis=1)
df['Full_Location'] = df['City Name'] + ", " + df['State Name']


df['Latitude'] = df['City Name'].apply(lambda x: city_coords.get(x, (22.9734, 78.6569))[0])
df['Longitude'] = df['City Name'].apply(lambda x: city_coords.get(x, (22.9734, 78.6569))[1])


df.to_csv("data/final_data.csv", index=False)
print("✅ Clean dataset with diverse cities ready!")