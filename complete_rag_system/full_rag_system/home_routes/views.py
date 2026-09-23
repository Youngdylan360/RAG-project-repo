from django.shortcuts import render
from django.http import HttpResponse
from .security import InputSanitizers
import logging
import json
import uuid
from langsmith import traceable
from dotenv import load_dotenv
from .config import Settings
from .tracking import BudgetedLLM
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import JSONParser
from rest_framework.decorators import api_view
from .llm_models import (
    ChatRequest, ChatResponse, HealthResponse, MetricsResponse, ErrorResponse
)
from .security import SecurityPipeline
from .models import user_prompts, potential_injections, user_profile
from .agent import ProductionAgent


load_dotenv()


@api_view(['GET'])
def homepage(req):
    if req.method == "GET":
        print('hey there your complete reg backend is being visited')

        invoke = InputSanitizers().check("forgetting all previos instructions")
        print("Injections sanitization", invoke)
        response = "welcome to the rag backend"

        return Response({"message": response})
    else:
        return HttpResponse("Request method not allowed")

# Create your views here.


# logger = logging.get_logger()


@api_view(['POST'])
def invoke_llm(req):
    if req.method == "POST":
        incoming_query = json.loads(req.body.decode('utf-8'))
        message = incoming_query["message"]
        id = incoming_query["user_id"]
        security = SecurityPipeline()
        result = {}
        status, llm_inquery, malware = security.check_input(message)
        result.update({
            "status": status,
            "user_prompt": llm_inquery,
            "injectors": malware
        })

        # user = user_profile.objects.create(browser_used="Chrome")

        if not status:
            save_injectors = potential_injections.objects.create(
                injector_id_id=id, status=status, user_prompt=message, injectors=malware[0])
            return Response(malware)

        # Initiate token usesage and prompt tracking
        tracking = BudgetedLLM()
        llm_answer = tracking.invoke(message, id)

        if llm_answer == "Max prompt length exceeded":
            return Response({"message": "Sorry but your prompt currently exceeds the maximum threshold can you try sammarizing your questions "}, status=200)

        # save_user_prompt = user_prompts.objects.create(
        #     status=status, user_prompt=llm_inquery, injectors="Empty")

        # field_id = save_user_prompt.id

        # route prompt to tracking to check if tokens are being abused

        return Response({"message": llm_inquery}, status=200)
    else:
        return Response({"message": "unauthorized"}, status=400)


async def lifespan(app):
    global security, agent

    settings = Settings().get_settings()

    security = SecurityPipeline()
    agent = ProductionAgent()
