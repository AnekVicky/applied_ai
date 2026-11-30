import os,csv,json
from collections import defaultdict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage,HumanMessage,ToolMessage


load_dotenv()
anek_applied_ai_key = os.getenv("anek_applied_ai_key")

#########################################
# STEP 1 : Read the csv file 
#########################################

DATA_FILE = r"/Users/anekkumarsingh/Documents/ai_ml_projects/applied_ai/agent_dev/data/expenses.csv"

def load_expenses():
    """ Loads every row of csv file and convert the amount to int"""

    with open(DATA_FILE,encoding='utf-8') as f :
         expenses = [{**row,'amount':int(row['amount'])} for row in csv.DictReader(f)]
         return expenses

#load_expenses()

################################################################
# STEP 2 : Tools (@tool turns python function into a tool)
################################################################

#@tool(parse_docstring=True)
def sum_by_category(month : str) -> dict:
    """ Get total spending for a month ,split by category .
        Use this first to find where money spent input arg : YYYY-MM ie. 2026-11"""
    
    rows =  [ row for row in load_expenses() if row['date'].startswith(month) ]

    if not rows:
        return {"error": f"No expense found for the month {month} .Use the format like YYYY-MM ."}

    category_summary = defaultdict(int)
    for row in rows:
        category = row['category']
        amount = row['amount']

        category_summary[category] += amount
    
    by_category_rev_order = dict( sorted(category_summary.items(),key=lambda x : x[1],reverse=True) )
    return {'month':month, 'total': sum(category_summary.values()), 'by_category':by_category_rev_order}


#@tool(parse_docstring=True)
def get_transactions(month:str,category:str) -> dict:
    """
    List every transaction for a month under each category.Use this to explain why category went up.
    Args: 
    month as YYYY-MM, category as string 
    """
    rows = [row for row in load_expenses() if row['date'].startswith(month) and row['category'].lower() == category.lower()]

    if not rows:
        return {'error':f'No transaction found for the month {month} under the category {category}'}

    # DEBUGG return json.dumps(rows,indent=2)
    return {'month':month,
            'category':category,
            'count':len(rows),
            'total': sum(row['amount'] for row in rows),
            'transactions':rows}


#print(sum_by_category('2026-08'))
print(get_transactions('2026-08','Food Delivery'))

TOOLS = [sum_by_category,get_transactions]
TOOLS_BY_NAME =  {tool.name:tool for tool in TOOLS }
