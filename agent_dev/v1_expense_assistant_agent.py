import os,csv,json
from collections import defaultdict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage,HumanMessage,ToolMessage


load_dotenv()
anek_applied_ai_key = os.getenv("anek_applied_ai_key")

llm_brain = ChatOpenAI(
    api_key=anek_applied_ai_key,
    model="gpt-5.6-luna",
    temperature=0,
    use_responses_api=True
)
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

@tool(parse_docstring=True)
def sum_by_category(month : str) -> dict:

    """
    Get total spending for a month, split by category.

    Args:
        month: Month in YYYY-MM format, e.g. 2026-11.
    """
    rows =  [ row for row in load_expenses() if row['date'].startswith(month) ]

    if not rows:
        return {"error": f"No expense found for the month {month} .Use the format like YYYY-MM ."}

    category_summary = defaultdict(int)
    for row in rows:
        category = row['category']
        amount = row['amount']

        category_summary[category] = category_summary[category] + amount
    
    by_category_rev_order = dict( sorted(category_summary.items(),key=lambda x : x[1],reverse=True) )
    return {'month':month, 'total': sum(category_summary.values()), 'by_category':by_category_rev_order}


@tool(parse_docstring=True)
def get_transactions(month:str,category:str) -> dict:
    """
    List every transaction for a month under a given category.

    Args:
        month: Month in YYYY-MM format.
        category: Expense category, e.g. Food Delivery.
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
#print(get_transactions('2026-08','Food Delivery'))

TOOLS = [sum_by_category,get_transactions]
TOOLS_BY_NAME =  {tool.name : tool for tool in TOOLS }

llm_with_tools = llm_brain.bind_tools(TOOLS)

################################################################
# STEP 3 : System Prompt
################################################################
SYSTEM_PROMPT = """
    Roal : You are an expert Personal Expense Assistant .
    Goal : calaulate the users expense for a month 
    Rules :
    - Always use tools to get the answer. Never guess or assume any answer.
    - If user tranasaction went up a lot for a month use the get_transactions tool to analyze.
    - Amounts are in Indian Ruppess ₹.
    - Use the date format as YYYY-MM-DD and month format as YYYY-MM.
    - give the answer in below format 
    - current year is 2026

    Total : ₹<this month> vs ₹<last month> (difference ₹<amount>)
    Category Change : ₹<last month> -> ₹<this month> (<change>)
    Main Reason : <biggest reason why increase in spend>
    Saving Tip : give one saving tip
"""

################################################################
# STEP 4 : The Agent Loop [Think -> Act -> Observe -> Repeat]
################################################################

def run_tool(name,args):
    if name not in TOOLS_BY_NAME :
        return {'error' : f'unknown tool {name}' }
    try:
        return TOOLS_BY_NAME[name].invoke(args)    
    except Exception as e:
        return {'error',f'error : {e}'}
    
MAX_STEPS = 5
def run_agent(user_message):
    state = [SystemMessage(content=SYSTEM_PROMPT),HumanMessage(content=user_message)]

    for step in range(1,MAX_STEPS):
        # THINK:
        response = llm_with_tools.invoke(state)
        state.append(response)

        if not response.tool_calls:
            print(f'\n\n [STEP : {step}] I have enough information ,writing the answer ')
            return response.text
        
        for i,tool_call in enumerate(response.tool_calls):

            #ACT:
            print(f'{i} tool call name -> {tool_call['name']} arguments  -> {tool_call['args']}')
            result = run_tool( tool_call['name'], tool_call['args'] )

            #OBSERVE:
            print(f'OBSERVE <- \n {json.dumps(result,indent=4)}')
            state.append(ToolMessage(content=json.dumps(result),tool_call_id = tool_call['id'] ))

            print_state(state)
            #print(f"Content: {result.content}")

    return 'Stopped : Max Limit Reached'

def print_state(state):
    print('============ State ====================')

    for i,message in enumerate(state):
        print(f'------------ Message - {i} ----------------')
        print(f'Type : {type(message).__name__}')
        print(f'Content : {message.content[:50]}')



################################################################
# STEP 5 : The Agent Loop [Think -> Act -> Observe -> Repeat]
################################################################

#user_question = 'why did I spent more in September than in August ?'
user_question = 'what is spending in august 2026?'
print(f'User Question : {user_question}')
answer = run_agent(user_question)
print(f'Answer : {answer}')


        
    
