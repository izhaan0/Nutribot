""" 
This code defines a DietClassifier class that automatically classifies any food item as Vegan, Vegetarian, or Non-Vegetarian based on its ingredients and product info.

🔍 How it works:

It scans the ingredients list, product name, and category labels.

It uses keyword matching to detect:

--> Non-veg items (like meat, fish, eggs, gelatin)

--> Vegetarian but not vegan (like dairy and honey)

--> Vegan ingredients (like legumes, grains, plant oils)

The logic ensures that if any animal-based item is found, it marks it Non-Veg, otherwise it proceeds to check for Vegetarian/Vegan.

💡 Key Features:

1. Provides confidence scores and reasoning for each prediction.

2. Supports emoji and color coding for use in web apps (like Streamlit).

3. Accepts both raw text and structured ingredient lists.

4. Flexible and extensible for additional keywords or logic.

--> Example:

Chicken Sandwich →  Non-Vegetarian

Cheese Pizza →  Vegetarian

Vegetable Salad →  Vegan


"""






import re
from typing import List, Union

class DietClassifier:
    """
    Classifies food products as Vegan, Vegetarian, or Non-Vegetarian
    based on ingredient lists or product information.
    """
    
    def __init__(self):
        # Non-vegetarian ingredients (meat, fish, etc.)
        self.non_veg_keywords = {
            # Meat products
            'beef', 'pork', 'chicken', 'turkey', 'duck', 'lamb', 'mutton', 'veal',
            'ham', 'bacon', 'sausage', 'pepperoni', 'salami', 'prosciutto', 'pastrami',
            'meat', 'poultry', 'game', 'venison', 'mutton', 'rabbit', 'kangaroo',
            'quail', 'boar', 'buffalo', 'bison', 'ox', 'offal', 'giblets', 'sweetbread',

            # Fish and seafood
            'fish', 'salmon', 'tuna', 'cod', 'mackerel', 'sardine', 'anchovy',
            'herring', 'tilapia', 'basa', 'catfish', 'snapper', 'sole',
            'shrimp', 'prawn', 'lobster', 'crab', 'oyster', 'mussel', 'clam',
            'scallop', 'squid', 'octopus', 'seafood', 'caviar', 'roe', 'eel', 'shark', 'anchovies',

            # Processed and regional non-veg foods
            'keema', 'seekh', 'kebab', 'tikka', 'nuggets', 'cutlet', 'meatball', 'paté',
            'spam', 'teriyaki chicken', 'grilled chicken', 'chicken wings', 'mutton curry',
            'fish sauce', 'shrimp paste', 'bonito flakes', 'liverwurst', 'blood sausage',

            # Other animal products
            'gelatin', 'gelatine', 'carmine', 'cochineal', 'isinglass',
            'lard', 'tallow', 'suet', 'rennet', 'pepsin', 'shellac',
            'casein', 'animal rennet', 'animal glycerin', 'animal enzyme',

            # Eggs
            'egg', 'eggs', 'albumin', 'egg white', 'egg yolk',
            'mayonnaise', 'mayo', 'custard', 'meringue', 'lecithin (from eggs)',

            # Animal fats
            'animal fat', 'beef fat', 'pork fat', 'chicken fat', 'duck fat',
            'drippings', 'schmaltz', 'ghee (if animal-sourced)',

            # Others (hidden animal sources)
            'broth', 'meat broth', 'chicken stock', 'beef stock', 'fish stock',
            'gravy (meat-based)', 'soup (meat-based)', 'bone broth'
        }

        
        # Vegetarian but not vegan ingredients (dairy, eggs)
        self.vegetarian_keywords = {
            # Dairy products
            'milk', 'cream', 'butter', 'cheese', 'yogurt', 'yoghurt',
            'whey', 'casein', 'lactose', 'dairy', 'ghee',
            'mozzarella', 'cheddar', 'parmesan', 'feta', 'ricotta',
            'paneer',  
            'condensed milk', 'evaporated milk', 'milk solids',
            'khoa', 'malai', 'buttermilk', 'curd', 'milk powder',

            # Sweeteners typically considered vegetarian
            'honey', 'beeswax', 'propolis', 'royal jelly', 'maple syrup',

            # Enzymes and additives (if derived from vegetarian sources)
            'vegetarian rennet', 'plant rennet', 'lactic acid (veg)', 'citric acid',

            # Others
            'herbs', 'spices', 'vegetarian', 'vegetarian protein', 'milk chocolate'
        }


        
        # Common vegan ingredients (for confidence boosting)
        self.vegan_keywords = {
            # Whole foods
            'vegetable', 'vegetables', 'fruit', 'fruits', 'grain', 'grains',
            'legume', 'legumes', 'bean', 'beans', 'lentil', 'lentils',
            'quinoa', 'rice', 'brown rice', 'basmati rice',
            'wheat', 'oat', 'barley', 'corn', 'millet', 'amaranth',

            # Protein sources
            'soy', 'tofu', 'tempeh', 'seitan', 'plant protein', 'textured vegetable protein', 'tvp',

            # Nuts & seeds
            'nuts', 'seeds', 'chia', 'flaxseed', 'sunflower seeds',
            'coconut', 'almond', 'cashew', 'walnut', 'peanut',
            'hazelnut', 'pecan', 'brazil nut', 'pumpkin seeds', 'hemp seeds',

            # Oils and fats
            'olive oil', 'sunflower oil', 'canola oil', 'vegetable oil',
            'coconut oil', 'avocado oil', 'sesame oil', 'mustard oil',

            # Sweeteners
            'maple syrup', 'agave syrup', 'molasses', 'date syrup', 'stevia',

            # Vegan alternatives
            'plant-based', 'vegan', 'vegan butter', 'vegan cheese',
            'non-dairy milk', 'almond milk', 'soy milk', 'coconut milk',
            'cashew milk', 'rice milk', 'oat milk',

            # Others
            'herbs', 'spices', 'nutritional yeast', 'vegetable broth', 'vegan chocolate',
            'jackfruit', 'mushroom', 'tofu scramble'
        }

    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text for analysis"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace and punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _contains_keywords(self, text: str, keywords: set) -> bool:
        """Check if text contains any of the specified keywords"""
        cleaned_text = self._clean_text(text)
        
        for keyword in keywords:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
            if re.search(pattern, cleaned_text):
                return True
        
        return False
    
    def classify_by_ingredients(self, ingredients: Union[str, List[str]]) -> dict:
        """
        Classify diet type based on ingredients list
        
        Args:
            ingredients: String of ingredients or list of ingredient strings
            
        Returns:
            dict with classification result and confidence
        """
        # Handle different input types
        if isinstance(ingredients, list):
            ingredient_text = ' '.join(str(ing) for ing in ingredients)
        else:
            ingredient_text = str(ingredients) if ingredients else ""
        
        # Agar ingredient mentioned nhi hai to 
        if not ingredient_text.strip():
            return {
                'diet_type': 'Unknown',
                'confidence': 0.0,
                'reason': 'No ingredient information provided'
            }
        
        # Check for non-vegetarian ingredients
        if self._contains_keywords(ingredient_text, self.non_veg_keywords):
            return {
                'diet_type': 'Non-Vegetarian',
                'confidence': 0.9,
                'reason': 'Contains meat, fish, or other animal-derived ingredients'
            }
        
        
        # Weight lower confidence if only minor non-veg (like eggs) found
        # minor_non_veg = {'egg', 'eggs', 'egg white', 'egg yolk', 'albumin', 'mayonnaise', 'mayo', 'custard', 'meringue'}

        # cleaned_text = self._clean_text(ingredient_text)
        # minor_hits = [kw for kw in minor_non_veg if re.search(r'\b' + re.escape(kw) + r'\b', cleaned_text)]
        # major_hits = [kw for kw in self.non_veg_keywords if kw not in minor_non_veg and re.search(r'\b' + re.escape(kw) + r'\b', cleaned_text)]

        # if major_hits:
        #     return {
        #         'diet_type': 'Non-Vegetarian',
        #         'confidence': 0.9,
        #         'reason': f"Contains non-veg item(s): {', '.join(major_hits)}"
        #     }
        # elif minor_hits:
        #     return {
        #         'diet_type': 'Non-Vegetarian',
        #         'confidence': 0.7,
        #         'reason': f"Contains egg-based ingredient(s): {', '.join(minor_hits)}"
        #     }

        
        # Check for vegetarian (but not vegan) ingredients
        if self._contains_keywords(ingredient_text, self.vegetarian_keywords):
            return {
                'diet_type': 'Vegetarian',
                'confidence': 0.8,
                'reason': 'Contains dairy products but no meat/fish or any animal-derived ingredients'
            }
        
        # Check for explicit vegan indicators
        if self._contains_keywords(ingredient_text, self.vegan_keywords):
            return {
                'diet_type': 'Vegan',
                'confidence': 0.7,
                'reason': 'Contains only plant-based ingredients'
            }
        
        # Default to vegan if no animal products detected
        return {
            'diet_type': 'Vegan',
            'confidence': 0.6,
            'reason': 'No animal-derived ingredients detected'
        }
    
    def classify_by_product_info(self, product_name: str = "", 
                               categories: str = "", 
                               ingredients: str = "") -> dict:
        """
        Classify diet type using multiple product information sources
        
        Args:
            product_name: Name of the product
            categories: Product categories
            ingredients: Ingredients list
            
        Returns:
            dict with classification result and confidence
        """
        # Combine all available text
        combined_text = f"{product_name} {categories} {ingredients}"
        
        # Use ingredients-based classification
        result = self.classify_by_ingredients(combined_text)
        
        # Boost confidence if product name/categories also indicate diet type
        product_text = f"{product_name} {categories}".lower()
        
        if any(keyword in product_text for keyword in ['meat', 'chicken', 'beef', 'fish', 'salmon','mutton']):
            if result['diet_type'] == 'Non-Vegetarian':
                result['confidence'] = min(0.95, result['confidence'] + 0.1)
        
        elif any(keyword in product_text for keyword in ['cheese', 'milk', 'dairy', 'yogurt','Paneer']):
            if result['diet_type'] == 'Vegetarian':
                result['confidence'] = min(0.9, result['confidence'] + 0.1)
        
        elif any(keyword in product_text for keyword in ['vegan', 'plant-based']):
            if result['diet_type'] == 'Vegan':
                result['confidence'] = min(0.95, result['confidence'] + 0.15)
        
        return result
    
    def get_diet_color(self, diet_type: str) -> str:
        """Get color code for diet type display"""
        color_map = {
            'Vegan': 'green',
            'Vegetarian': 'orange', 
            'Non-Vegetarian': 'red',
            'Unknown': 'gray'
        }
        return color_map.get(diet_type, 'gray')
    
    def get_diet_emoji(self, diet_type: str) -> str:
        """Get emoji for diet type"""
        emoji_map = {
            'Vegan': '🌱',
            'Vegetarian': '🥛',
            'Non-Vegetarian': '🥩',
            'Unknown': '❓'
        }
        return emoji_map.get(diet_type, '❓')

# Example usage and testing
if __name__ == "__main__":
    classifier = DietClassifier()
    
    # Test cases
    test_cases = [
        {
            'name': 'Chicken Sandwich',
            'ingredients': 'bread, chicken breast, lettuce, tomato, mayonnaise',
            'expected': 'Non-Vegetarian'
        },
        {
            'name': 'Cheese Pizza',
            'ingredients': 'wheat flour, tomato sauce, mozzarella cheese, olive oil',
            'expected': 'Vegetarian'
        },
        {
            'name': 'Vegetable Salad',
            'ingredients': 'lettuce, tomato, cucumber, olive oil, vinegar',
            'expected': 'Vegan'
        },
        {
            'name': 'Salmon Fillet',
            'ingredients': 'salmon, salt, pepper',
            'expected': 'Non-Vegetarian'
        },
        {
            'name': 'Britania Cake',
            'ingredients': 'sugar , wheat flour , water ,milk , vegeatable oil , egg',
            'expected': 'Vegetarian'
        }
    ]
    
    print("Diet Classification Test Results:")
    print("=" * 50)
    
    for test in test_cases:
        result = classifier.classify_by_ingredients(test['ingredients'])
        emoji = classifier.get_diet_emoji(result['diet_type'])
        
        print(f"\nProduct: {test['name']}")
        print(f"Ingredients: {test['ingredients']}")
        print(f"Classification: {emoji} {result['diet_type']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Reason: {result['reason']}")
        print(f"Expected: {test['expected']} ✓" if result['diet_type'] == test['expected'] else f"Expected: {test['expected']} ✗")
